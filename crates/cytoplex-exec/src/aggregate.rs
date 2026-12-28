//! The aggregation of task 6.19: a store whose cells are the groups of a cell column of
//! another store.
//!
//! Does: [`aggregate_store`] reads the column `by` of the source store's cell table and
//! makes its distinct values the groups, in scanpy's order (`sc.get.aggregate`, through
//! a pandas categorical): an `Enum` column in its category order, an integer one by
//! value, a string one by its bytes; a null value is in no group, and a value no cell
//! has is no group. Several columns `by` (task 6.20) group by the combinations some
//! cell has, ordered by the first column, then the next, each named by its values
//! joined with `_` (scanpy's `_combine_categories`; two combinations with one name are
//! refused, `CP-E130`). It streams the layer's cell blocks once and sums each group's rows:
//! within a block its cells in table order into a dense `f64` scratch row, then the
//! block's partial row added to the group's running sparse row (features increasing), so
//! the sums depend on the store's cell blocks only, never on the thread count (R11), and
//! integer counts sum exactly (below 2^53). It writes the target store: one row per
//! group (its `cell_id` the group name, each column `by` at the group's first cell, so
//! an `Enum` keeps its categories, and `n_cells`), the layer of sums (`sum`: the
//! layer's dtype, `float32` rounded once from the `f64` sum, `uint32` refused past its
//! range; `mean`: `float32` of the `f64` sum over the cells), stored zeros dropped (R9),
//! the source's feature table, and the cell embedding `<by>_centroids` when asked, the row
//! of each group's first cell, checked equal on every cell of the group. The source's
//! tiling, every write atomic (the target appears only when complete).
//! Does not: run a plan (the caller writes the source store from the aggregate's input
//! plan first, and rebases the steps above onto the target), hold anything dense
//! beyond one scratch row of `n_features` values (the sums stay sparse, R8), or carry the
//! source's lineage (the target is new data).

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, LayerDtype};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    AGGREGATE_BLOCKS_IN_FLIGHT, Aggregate, AggregateHow, CostEstimate, GROUP_SIZE_COLUMN,
    MemoryLimit,
};
use cytoplex_store::{
    AtlasSource, AxisSelection, CellBlock, CellValues, Embedding, FloatValues, LayerReader,
    LayerSpec, LayerWriteOptions, StoreStorage, StoreWriter, TableAxis, TileGrid, ValueDtype,
    read_embedding, read_table,
};
use polars::prelude::{Column, DataFrame, DataType, IdxCa, IdxSize, IntoColumn, NamedFrom, Series};

use crate::finite::check_finite;
use crate::pipeline::ExecuteOptions;

/// The cell ID column (format.md §5.2).
const CELL_ID: &str = "cell_id";

/// The groups of a cell column: each cell's group, and each group's name, first cell
/// and size, in group order.
#[derive(Debug, Default)]
struct Groups {
    /// The group of each cell, `None` for a null value.
    of_cell: Vec<Option<u32>>,
    names: Vec<String>,
    first_cell: Vec<u64>,
    sizes: Vec<u64>,
}

/// How the labels of a column sort, as pandas orders a categorical's categories.
enum Order {
    /// By position in the `Enum`'s categories.
    Categories(HashMap<String, usize>),
    /// By integer value.
    Integer,
    /// By bytes.
    Text,
}

/// One column of `by`: each cell's level (`None` for null) and the levels some cell
/// has, in scanpy's order.
fn column_levels(
    cells: &DataFrame,
    by: &str,
    store: &str,
) -> Result<(Vec<Option<u32>>, Vec<String>), CytoplexError> {
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: format!("{store}/cells.parquet"),
        problem,
    };
    let series = cells
        .column(by)
        .map_err(|error| corrupt(error.to_string()))?
        .as_materialized_series()
        .clone();
    let order = match series.dtype() {
        DataType::Enum(categories, _) => Order::Categories(
            categories
                .categories()
                .values_iter()
                .enumerate()
                .map(|(position, label)| (label.to_owned(), position))
                .collect(),
        ),
        dtype if dtype.is_integer() => Order::Integer,
        _ => Order::Text,
    };
    let text = series
        .cast(&DataType::String)
        .map_err(|error| corrupt(error.to_string()))?;
    let text = text.str().map_err(|error| corrupt(error.to_string()))?;
    let mut levels: Vec<&str> = Vec::new();
    let mut seen: HashMap<&str, ()> = HashMap::new();
    for label in text.iter().flatten() {
        if seen.insert(label, ()).is_none() {
            levels.push(label);
        }
    }
    match &order {
        Order::Categories(positions) => {
            levels.sort_by_key(|label| positions.get(*label).copied().unwrap_or(usize::MAX));
        }
        Order::Integer => levels.sort_by_key(|label| label.parse::<i128>().unwrap_or(i128::MAX)),
        Order::Text => levels.sort_unstable(),
    }
    let code: HashMap<&str, u32> = levels
        .iter()
        .enumerate()
        .map(|(index, label)| (*label, u32::try_from(index).unwrap_or(u32::MAX)))
        .collect();
    Ok((
        text.iter()
            .map(|label| label.and_then(|label| code.get(label).copied()))
            .collect(),
        levels.iter().map(|label| (*label).to_owned()).collect(),
    ))
}

impl Groups {
    /// The groups of the columns `by` of `cells` (the source store's cell table): the
    /// combinations of their levels some cell has (a null in any column is no group),
    /// ordered by the first column, then the next (scanpy's `_combine_categories`),
    /// each named by its levels joined with `_`.
    fn of(cells: &DataFrame, by: &[String], store: &str) -> Result<Self, CytoplexError> {
        let columns = by
            .iter()
            .map(|column| column_levels(cells, column, store))
            .collect::<Result<Vec<_>, _>>()?;
        let n_cells = cells.height();
        let keys: Vec<Option<Vec<u32>>> = (0..n_cells)
            .map(|cell| columns.iter().map(|(codes, _)| codes[cell]).collect())
            .collect();
        // key -> (first cell, size), then sorted by key.
        let mut found: HashMap<&[u32], (u64, u64)> = HashMap::new();
        for (cell, key) in keys.iter().enumerate() {
            let Some(key) = key else { continue };
            found
                .entry(key.as_slice())
                .and_modify(|(_, size)| *size += 1)
                .or_insert((cell as u64, 1));
        }
        let mut found: Vec<(&[u32], u64, u64)> = found
            .into_iter()
            .map(|(key, (first, size))| (key, first, size))
            .collect();
        found.sort_unstable_by(|left, right| left.0.cmp(right.0));
        let names: Vec<String> = found
            .iter()
            .map(|(key, ..)| {
                key.iter()
                    .zip(&columns)
                    .map(|(code, (_, levels))| levels[*code as usize].as_str())
                    .collect::<Vec<_>>()
                    .join("_")
            })
            .collect();
        let by_name = by.join(", ");
        if names.iter().any(String::is_empty) {
            return Err(CytoplexError::AggregateGroups {
                by: by_name,
                problem: "a group is named '' and a cell ID is never empty (format.md section \
                          5.2)"
                    .to_owned(),
            });
        }
        let mut unique: HashMap<&str, usize> = HashMap::new();
        for (group, name) in names.iter().enumerate() {
            if let Some(earlier) = unique.insert(name.as_str(), group) {
                let values = |group: usize| {
                    found[group]
                        .0
                        .iter()
                        .zip(&columns)
                        .map(|(code, (_, levels))| format!("'{}'", levels[*code as usize]))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                return Err(CytoplexError::AggregateGroupNames {
                    by: by
                        .iter()
                        .map(|column| format!("'{column}'"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    name: name.clone(),
                    first: values(earlier),
                    second: values(group),
                });
            }
        }
        let index: HashMap<&[u32], u32> = found
            .iter()
            .enumerate()
            .map(|(group, (key, ..))| (*key, u32::try_from(group).unwrap_or(u32::MAX)))
            .collect();
        Ok(Self {
            of_cell: keys
                .iter()
                .map(|key| {
                    key.as_ref()
                        .and_then(|key| index.get(key.as_slice()).copied())
                })
                .collect(),
            names,
            first_cell: found.iter().map(|(_, first, _)| *first).collect(),
            sizes: found.iter().map(|(.., size)| *size).collect(),
        })
    }

    fn len(&self) -> usize {
        self.names.len()
    }
}

/// Aggregate the store at `source` as `aggregate` says (its column `by`, layer, `how`
/// and centroids) into a new store at `target`; what it was priced to hold. Reads
/// the layer's tiles on `options.threads` threads; checks `options.control` for a
/// cancel once per cell block. The result does not depend on the threads (R11), nor on
/// `limit`: with one, fewer cell blocks are read at once if that is what fits.
///
/// # Errors
/// - `CP-E401` if summing the groups found does not fit `limit`, before the layer is read.
/// - `CP-E128` for a group named `''`, a `uint32` sum beyond its range, or centroids
///   that differ between two cells of a group.
/// - `CP-E503` if the run is cancelled.
/// - `CP-E502` if the threads cannot be started.
/// - The store reader's and writer's errors (`CP-E109`, `CP-E110`, `CP-E113`, ...);
///   `CP-E118` if `target` exists.
pub fn aggregate_store(
    source: &Path,
    target: &Path,
    aggregate: &Aggregate,
    options: &ExecuteOptions,
    limit: Option<MemoryLimit>,
) -> Result<CostEstimate, CytoplexError> {
    let store = source.display().to_string();
    let schema = cytoplex_store::open_atlas_schema(source)?;
    let cells = read_table(source, TableAxis::Cells)?;
    let features = read_table(source, TableAxis::Features)?;
    let groups = Groups::of(&cells, aggregate.by(), &store)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads.get())
        .thread_name(|index| format!("cytoplex-aggregate-{index}"))
        .build()
        .map_err(|error| CytoplexError::ThreadStart {
            threads: options.threads.get() as u64,
            problem: error.to_string(),
        })?;
    let storage = Arc::new(StoreStorage::open(source)?);
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
    let reader = LayerReader::open(storage, &store, aggregate.layer(), grid)?;
    let n_groups = groups.len() as u64;
    let (in_flight, densest) = match limit {
        None => (AGGREGATE_BLOCKS_IN_FLIGHT, 100),
        Some(limit) => {
            let densest = AtlasSource::new(source.to_path_buf(), None)
                .densest_block_percent(aggregate.layer(), grid)?;
            let in_flight = aggregate.blocks_within(&schema, n_groups, densest, limit)?;
            (in_flight, densest)
        }
    };
    let estimate = aggregate.estimate(&schema, n_groups, densest, in_flight);
    let in_flight = usize::try_from(in_flight)
        .ok()
        .and_then(NonZeroUsize::new)
        .unwrap_or(NonZeroUsize::MIN);
    let layer_dtype = schema
        .layers
        .iter()
        .find(|layer| layer.name == aggregate.layer())
        .map_or(LayerDtype::Float32, |layer| layer.dtype);
    let n_features = usize::try_from(schema.n_features).unwrap_or(usize::MAX);
    let control = &options.control;
    let sums = pool.install(|| {
        let mut sums = GroupSums::new(groups.len(), n_features);
        let blocks = reader.cell_blocks(&AxisSelection::All, &AxisSelection::All, in_flight)?;
        for block in blocks {
            control.check()?;
            let block = block?;
            check_finite("aggregate", aggregate.layer(), &block.block)?;
            sums.add_block(&block.cells, &block.block, &groups.of_cell);
        }
        control.check()?;
        Ok::<_, CytoplexError>(sums)
    })?;
    let output_dtype = aggregate.how().output_dtype(layer_dtype);
    let value_dtype = match output_dtype {
        LayerDtype::Float32 => ValueDtype::F32,
        LayerDtype::Uint32 => ValueDtype::U32,
    };
    let layer = LayerSpec {
        name: aggregate.layer().to_owned(),
        dtype: value_dtype,
        options: LayerWriteOptions::default(),
    };
    let mut writer = StoreWriter::create(target, &features, &[layer], schema.tiling, false)?;
    for column in &schema.features.columns {
        if let ColumnDtype::Enum { ordered: true, .. } = column.dtype {
            writer.mark_ordered(TableAxis::Features, &column.name);
        }
    }
    for by in aggregate.by().iter().filter(|by| *by != CELL_ID) {
        if let Some(ColumnDtype::Enum { ordered: true, .. }) = schema
            .cells
            .columns
            .iter()
            .find(|column| column.name == *by)
            .map(|column| &column.dtype)
        {
            writer.mark_ordered(TableAxis::Cells, by);
        }
    }
    let rows_per_push = usize::try_from(schema.tiling.cell_block_size).unwrap_or(usize::MAX);
    let mut rows = sums.rows;
    for start in (0..groups.len()).step_by(rows_per_push.max(1)) {
        control.check()?;
        let end = (start + rows_per_push).min(groups.len());
        let block = rows_block(
            aggregate,
            &groups,
            &mut rows[start..end],
            start,
            value_dtype,
            schema.n_features,
        )?;
        writer.push(&[block])?;
    }
    if let Some(name) = aggregate.centroids() {
        writer.add_embedding(group_rows(
            &read_embedding(source, name)?,
            &groups,
            aggregate,
        )?);
    }
    writer.finish(&cell_table(&cells, &groups, aggregate, &store)?, None)?;
    Ok(estimate)
}

/// Each group's running sum: features increasing, `f64` values.
struct GroupSums {
    rows: Vec<Vec<(u32, f64)>>,
    /// One dense row of the features, all 0 between groups.
    scratch: Vec<f64>,
    /// The features of `scratch` touched by the current group, and whether each is.
    touched: Vec<u32>,
    is_touched: Vec<bool>,
}

impl GroupSums {
    fn new(n_groups: usize, n_features: usize) -> Self {
        Self {
            rows: vec![Vec::new(); n_groups],
            scratch: vec![0.0; n_features],
            touched: Vec::new(),
            is_touched: vec![false; n_features],
        }
    }

    /// Add the rows of `block` (cells at table positions `cells`) to their groups:
    /// each group's rows of the block in table order into the scratch row, then that
    /// partial row onto the group's running sum.
    fn add_block(&mut self, cells: &[u64], block: &CellBlock, of_cell: &[Option<u32>]) {
        let mut rows: Vec<(u32, usize)> = cells
            .iter()
            .enumerate()
            .filter_map(|(row, cell)| {
                let group = usize::try_from(*cell)
                    .ok()
                    .and_then(|cell| of_cell.get(cell).copied().flatten())?;
                Some((group, row))
            })
            .collect();
        // Stable: a group's rows stay in table order.
        rows.sort_by_key(|(group, _)| *group);
        let indptr = block.indptr();
        let indices = block.indices();
        let values = block.data();
        let mut start = 0;
        while start < rows.len() {
            let group = rows[start].0;
            let end = start + rows[start..].partition_point(|(other, _)| *other == group);
            for &(_, row) in &rows[start..end] {
                let from = usize::try_from(indptr[row]).unwrap_or(usize::MAX);
                let to = usize::try_from(indptr[row + 1]).unwrap_or(usize::MAX);
                for entry in from..to {
                    let feature = indices[entry];
                    let value = match values {
                        CellValues::F32(values) => f64::from(values[entry]),
                        CellValues::U32(values) => f64::from(values[entry]),
                    };
                    let position = feature as usize;
                    if !self.is_touched[position] {
                        self.is_touched[position] = true;
                        self.touched.push(feature);
                    }
                    self.scratch[position] += value;
                }
            }
            self.touched.sort_unstable();
            let partial: Vec<(u32, f64)> = self
                .touched
                .iter()
                .map(|&feature| {
                    let position = feature as usize;
                    self.is_touched[position] = false;
                    (feature, std::mem::take(&mut self.scratch[position]))
                })
                .collect();
            self.touched.clear();
            let running = &mut self.rows[group as usize];
            *running = merge(std::mem::take(running), partial);
            start = end;
        }
    }
}

/// The sum of two sparse rows (features increasing): `left + right` feature by feature.
fn merge(left: Vec<(u32, f64)>, right: Vec<(u32, f64)>) -> Vec<(u32, f64)> {
    if left.is_empty() {
        return right;
    }
    let mut merged = Vec::with_capacity(left.len() + right.len());
    let mut left = left.into_iter().peekable();
    let mut right = right.into_iter().peekable();
    loop {
        match (left.peek(), right.peek()) {
            (Some(&(feature, value)), Some(&(other, more))) => {
                if feature == other {
                    merged.push((feature, value + more));
                    left.next();
                    right.next();
                } else if feature < other {
                    merged.push((feature, value));
                    left.next();
                } else {
                    merged.push((other, more));
                    right.next();
                }
            }
            (Some(_), None) => merged.extend(left.by_ref()),
            (None, Some(_)) => merged.extend(right.by_ref()),
            (None, None) => return merged,
        }
    }
}

/// The CSR block of groups `first..first + rows.len()` (their sums taken out of
/// `rows`), in the layer's output dtype; stored zeros are dropped (R9).
fn rows_block(
    aggregate: &Aggregate,
    groups: &Groups,
    rows: &mut [Vec<(u32, f64)>],
    first: usize,
    dtype: ValueDtype,
    n_features: u64,
) -> Result<CellBlock, CytoplexError> {
    let mut indptr = Vec::with_capacity(rows.len() + 1);
    indptr.push(0_u64);
    let mut indices = Vec::new();
    let mut floats = Vec::new();
    let mut integers = Vec::new();
    for (offset, row) in rows.iter_mut().enumerate() {
        let group = first + offset;
        let size = groups.sizes[group] as f64;
        for (feature, sum) in std::mem::take(row) {
            let value = match aggregate.how() {
                AggregateHow::Sum => sum,
                AggregateHow::Mean => sum / size,
            };
            if value == 0.0 {
                continue;
            }
            indices.push(feature);
            match dtype {
                // Rounded once, to nearest, from the f64 sum.
                #[allow(clippy::cast_possible_truncation)]
                ValueDtype::F32 => floats.push(value as f32),
                ValueDtype::U32 => {
                    if value > f64::from(u32::MAX) {
                        return Err(CytoplexError::AggregateGroups {
                            by: aggregate.by_name(),
                            problem: format!(
                                "group '{}' sums to {value} in uint32 layer '{}', above \
                                 uint32's 4294967295; aggregate a float32 copy of the \
                                 layer, or how='mean'",
                                groups.names[group],
                                aggregate.layer()
                            ),
                        });
                    }
                    // A sum of uint32 values: a whole number within range.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    integers.push(value as u32);
                }
            }
        }
        indptr.push(indices.len() as u64);
    }
    match dtype {
        ValueDtype::F32 => CellBlock::from_f32(indptr, indices, floats, n_features),
        ValueDtype::U32 => CellBlock::from_u32(indptr, indices, integers, n_features),
    }
}

/// The aggregated cell table: `cell_id` (the group names), the column `by` at each
/// group's first cell, `n_cells`.
fn cell_table(
    cells: &DataFrame,
    groups: &Groups,
    aggregate: &Aggregate,
    store: &str,
) -> Result<DataFrame, CytoplexError> {
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: format!("{store}/cells.parquet"),
        problem,
    };
    let mut columns: Vec<Column> =
        vec![Series::new(CELL_ID.into(), groups.names.clone()).into_column()];
    let positions = groups
        .first_cell
        .iter()
        .map(|cell| IdxSize::try_from(*cell))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| corrupt("a cell position is beyond Polars' index".to_owned()))?;
    let positions = IdxCa::from_vec("cells".into(), positions);
    for by_column in aggregate.by().iter().filter(|by| *by != CELL_ID) {
        let by = cells
            .column(by_column)
            .map_err(|error| corrupt(error.to_string()))?
            .as_materialized_series()
            .take(&positions)
            .map_err(|error| corrupt(error.to_string()))?;
        columns.push(by.into_column());
    }
    let sizes: Vec<i64> = groups
        .sizes
        .iter()
        .map(|size| i64::try_from(*size).unwrap_or(i64::MAX))
        .collect();
    columns.push(Series::new(GROUP_SIZE_COLUMN.into(), sizes).into_column());
    DataFrame::new_infer_height(columns).map_err(|error| corrupt(error.to_string()))
}

/// The rows of `embedding` (one per source cell) at each group's first cell, checked
/// equal, bit for bit, on every cell of the group.
fn group_rows(
    embedding: &Embedding,
    groups: &Groups,
    aggregate: &Aggregate,
) -> Result<Embedding, CytoplexError> {
    let width = usize::try_from(embedding.width).unwrap_or(usize::MAX);
    let differs = |cell: usize, first: usize| match &embedding.values {
        FloatValues::F32(values) => values[cell * width..(cell + 1) * width]
            .iter()
            .zip(&values[first * width..(first + 1) * width])
            .any(|(left, right)| left.to_bits() != right.to_bits()),
        FloatValues::F64(values) => values[cell * width..(cell + 1) * width]
            .iter()
            .zip(&values[first * width..(first + 1) * width])
            .any(|(left, right)| left.to_bits() != right.to_bits()),
    };
    for (cell, group) in groups.of_cell.iter().enumerate() {
        let Some(group) = group else { continue };
        let first = usize::try_from(groups.first_cell[*group as usize]).unwrap_or(usize::MAX);
        if differs(cell, first) {
            return Err(CytoplexError::AggregateGroups {
                by: aggregate.by_name(),
                problem: format!(
                    "the cells of group '{}' have different rows of embedding '{}', so \
                     it has no one row per group (it is carried over as the centroids \
                     metacells(into='{}') writes)",
                    groups.names[*group as usize],
                    embedding.name,
                    aggregate.by_name()
                ),
            });
        }
    }
    let positions = groups
        .first_cell
        .iter()
        .map(|cell| usize::try_from(*cell).unwrap_or(usize::MAX));
    let rows = positions.flat_map(|cell| cell * width..(cell + 1) * width);
    Ok(Embedding {
        name: embedding.name.clone(),
        axis: Axis::Cells,
        width: embedding.width,
        values: embedding.values.take(rows),
        // Means of groups are not the PCA's cells.
        pca: None,
    })
}

#[cfg(test)]
mod tests {
    use super::merge;

    #[test]
    fn merge_adds_shared_features_and_keeps_the_rest_in_order() {
        let left = vec![(0, 1.0), (3, 2.0), (7, 4.0)];
        let right = vec![(1, 0.5), (3, 1.0), (9, 2.0)];
        assert_eq!(
            merge(left, right),
            vec![(0, 1.0), (1, 0.5), (3, 3.0), (7, 4.0), (9, 2.0)]
        );
        assert_eq!(merge(Vec::new(), vec![(2, 1.0)]), vec![(2, 1.0)]);
        assert_eq!(merge(vec![(2, 1.0)], Vec::new()), vec![(2, 1.0)]);
    }
}
