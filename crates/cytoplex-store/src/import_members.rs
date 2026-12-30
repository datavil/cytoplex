//! Embeddings and graphs of an AnnData input (issue 57): `obsm`, `varm` and `obsp` of an
//! `.h5ad` file or Zarr folder.
//!
//! Does: say from the metadata alone which members a store can hold and which it cannot
//! ([`plan_members`], used by `convert` and `scan`, so both offer the same ones), and read
//! one of them whole ([`ImportMember::read`]): dense arrays of `obsm` and `varm` as cell and
//! feature embeddings, `obsp` (`csr_matrix`, `csc_matrix` or dense) as graphs in canonical
//! CSR (repeated entries summed as scipy does, stored zeros kept). `float32` stays so;
//! `float64`, integers and booleans are `float64`. `float16` is not read, as in a layer.
//! Does not: read `varp`, `uns` or `raw`, or tables and sparse matrices in `obsm` and `varm`
//! (format.md §12); those of `obsm`, `varm`, `obsp` and `varp`, and the tissue images of
//! `uns/spatial`, are named as left out.
//!
//! Memory: the member read, plus a slab of [`SLAB_VALUES`] values of 8 bytes. A
//! `csc_matrix` is held twice while it is turned into CSR.

use std::ops::AddAssign;

use cytoplex_core::{Axis, EmbeddingSchema, FloatDtype, GraphSchema, member_name_problem};
use cytoplex_error::CytoplexError;

use crate::embedding_io::{Embedding, FloatValues};
use crate::graph_io::Graph;
use crate::import_file::{
    ElementKind, InputArray, InputFile, attr_u64s, element_kind, read_all, read_rows, read_slice,
    read_values,
};
use crate::import_h5_matrix::{SPARSE_ADVICE, SparseParts, check_index, check_indptr};
use crate::import_h5ad::{checked_encoding, expect_kind};

/// Values read at once.
const SLAB_VALUES: usize = 8 << 20;

/// Where scanpy and squidpy keep tissue images (issue 100).
const SPATIAL: &str = "uns/spatial";

/// An embedding or a graph, read whole.
pub(crate) enum StoredMember {
    Embedding(Embedding),
    Graph(Graph),
}

/// The members of `obsm`, `varm`, `obsp` and `varp`: those a store can hold, and those it
/// cannot, each as its path and why.
pub(crate) struct MemberPlan<'a> {
    pub members: Vec<ImportMember<'a>>,
    pub left_out: Vec<String>,
}

/// One member a store can hold, not read yet.
pub(crate) struct ImportMember<'a> {
    file: &'a InputFile,
    /// Its path in the file, such as `obsm/X_pca`.
    member: String,
    name: String,
    dtype: FloatDtype,
    content: Content,
}

enum Content {
    Embedding {
        axis: Axis,
        array: InputArray,
        rows: u64,
        width: u64,
    },
    /// `by_column`: a `csc_matrix`.
    Sparse {
        parts: SparseParts,
        by_column: bool,
        n_cells: u64,
    },
    DenseGraph {
        array: InputArray,
        n_cells: u64,
    },
}

/// Every member of `obsm`, `varm`, `obsp` and `varp` of `file`, whose `obs` and `var` have
/// `n_cells` and `n_features` rows. Reads metadata only.
///
/// # Errors
/// `CP-E121` for a member with other rows than `obs` or `var`, or a broken sparse matrix;
/// `CP-E110` if the file cannot be read.
pub(crate) fn plan_members(
    file: &InputFile,
    n_cells: u64,
    n_features: u64,
) -> Result<MemberPlan<'_>, CytoplexError> {
    let groups = ["obsm", "varm", "obsp", "varp"];
    let mut plan = plan_members_of(file, n_cells, n_features, &groups, &[])?;
    if file.exists(SPATIAL)
        && (file.find_group(SPATIAL)?.is_none() || !file.member_names(SPATIAL)?.is_empty())
    {
        plan.left_out
            .push(format!("{SPATIAL} (tissue images are not stored)"));
    }
    Ok(plan)
}

/// [`plan_members`] of `groups` only, without the members whose paths are in `skipped`.
///
/// # Errors
/// As [`plan_members`].
pub(crate) fn plan_members_of<'a>(
    file: &'a InputFile,
    n_cells: u64,
    n_features: u64,
    groups: &[&str],
    skipped: &[String],
) -> Result<MemberPlan<'a>, CytoplexError> {
    let mut plan = MemberPlan {
        members: Vec::new(),
        left_out: Vec::new(),
    };
    for &group in groups {
        if !file.exists(group) {
            continue;
        }
        if file.find_group(group)?.is_none() {
            plan.left_out.push(format!("{group} (it is not a group)"));
            continue;
        }
        for name in file.member_names(group)? {
            let member = format!("{group}/{name}");
            if skipped.contains(&member) {
                continue;
            }
            let is_graph = group == "obsp";
            let problem = if group == "varp" {
                Some("graphs of features are not stored".to_owned())
            } else {
                member_name_problem(&name)
                    .map(|rule| format!("not a valid name: {rule}"))
                    .or_else(|| {
                        let taken = plan.members.iter().find(|other| {
                            other.is_graph() == is_graph && other.name.eq_ignore_ascii_case(&name)
                        })?;
                        Some(format!("{} has that name", taken.member))
                    })
            };
            if let Some(problem) = problem {
                plan.left_out.push(format!("{member} ({problem})"));
                continue;
            }
            let found = match group {
                "obsm" => embedding(file, &member, Axis::Cells, n_cells),
                "varm" => embedding(file, &member, Axis::Features, n_features),
                _ => graph(file, &member, n_cells),
            };
            match found {
                Ok((content, dtype)) => plan.members.push(ImportMember {
                    file,
                    member,
                    name,
                    dtype,
                    content,
                }),
                // What an importer cannot read, as opposed to what is damaged.
                Err(CytoplexError::UnsupportedInput { problem, .. }) => {
                    plan.left_out.push(format!("{member} ({problem})"));
                }
                Err(error) => return Err(error),
            }
        }
    }
    Ok(plan)
}

/// The dtype a store keeps the values of `array` in.
fn float_dtype(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<FloatDtype, CytoplexError> {
    match element_kind(file, member, array)? {
        (ElementKind::Float(4), _) => Ok(FloatDtype::Float32),
        (ElementKind::Text | ElementKind::Other, text) => {
            Err(file.unsupported(member, &format!("its values are {text}"), "store numbers"))
        }
        _ => Ok(FloatDtype::Float64),
    }
}

fn shape_error(file: &InputFile, member: &str, found: &[u64], wanted: &str) -> CytoplexError {
    CytoplexError::InvalidInput {
        path: file.label(member),
        location: "the whole member".to_owned(),
        problem: format!("its shape is {found:?}, but obs and var give {wanted}"),
        advice: "save the file again with anndata, which keeps its members aligned".to_owned(),
    }
}

/// The dense 2-d array `member` as an embedding of `rows` rows.
fn embedding(
    file: &InputFile,
    member: &str,
    axis: Axis,
    rows: u64,
) -> Result<(Content, FloatDtype), CytoplexError> {
    let accepted = "store embeddings as dense arrays";
    let Some(array) = file.find_array(member)? else {
        let group = file.group(member, accepted)?;
        let kind = checked_encoding(file, member, &group, accepted)?;
        return Err(file.unsupported(
            member,
            &format!("it is a {kind}, not a dense array"),
            accepted,
        ));
    };
    let kind = checked_encoding(file, member, &array, accepted)?;
    expect_kind(file, member, &kind, &["array"], accepted)?;
    let dtype = float_dtype(file, member, &array)?;
    let shape = array.shape();
    if shape.first().is_some_and(|&found| found != rows) {
        return Err(shape_error(file, member, &shape, &format!("{rows} rows")));
    }
    let width = match shape[..] {
        [_, width] if width > 0 => width,
        _ => {
            return Err(file.unsupported(
                member,
                &format!("its shape is {shape:?}, not rows x components"),
                accepted,
            ));
        }
    };
    let content = Content::Embedding {
        axis,
        array,
        rows,
        width,
    };
    Ok((content, dtype))
}

/// The matrix `member` of `n_cells x n_cells` as a graph.
fn graph(
    file: &InputFile,
    member: &str,
    n_cells: u64,
) -> Result<(Content, FloatDtype), CytoplexError> {
    let accepted = "store graphs as csr_matrix, csc_matrix or dense arrays";
    let check_shape = |shape: &[u64]| {
        if shape == [n_cells, n_cells] {
            return Ok(());
        }
        let wanted = format!("[{n_cells}, {n_cells}]");
        Err(shape_error(file, member, shape, &wanted))
    };
    if let Some(array) = file.find_array(member)? {
        let kind = checked_encoding(file, member, &array, accepted)?;
        expect_kind(file, member, &kind, &["array"], accepted)?;
        let dtype = float_dtype(file, member, &array)?;
        check_shape(&array.shape())?;
        return Ok((Content::DenseGraph { array, n_cells }, dtype));
    }
    let group = file.group(member, accepted)?;
    let kind = checked_encoding(file, member, &group, accepted)?;
    expect_kind(file, member, &kind, &["csr_matrix", "csc_matrix"], accepted)?;
    let shape = attr_u64s(&group, "shape")
        .ok_or_else(|| file.unsupported(member, "it has no shape attribute", accepted))?;
    check_shape(&shape)?;
    // A missing or misshapen part is damage, not a kind of matrix that is not read.
    let parts = SparseParts::open(file, member, n_cells, n_cells).map_err(|error| match error {
        CytoplexError::UnsupportedInput { path, problem, .. } => CytoplexError::InvalidInput {
            path,
            location: "the whole matrix".to_owned(),
            problem,
            advice: SPARSE_ADVICE.to_owned(),
        },
        other => other,
    })?;
    let dtype = float_dtype(file, &format!("{member}/data"), &parts.data)?;
    let by_column = kind == "csc_matrix";
    let content = Content::Sparse {
        parts,
        by_column,
        n_cells,
    };
    Ok((content, dtype))
}

impl ImportMember<'_> {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn is_graph(&self) -> bool {
        !matches!(self.content, Content::Embedding { .. })
    }

    /// Its entry of a scanned atlas's schema, if it is an embedding.
    pub(crate) fn embedding_schema(&self) -> Option<EmbeddingSchema> {
        let Content::Embedding { axis, width, .. } = &self.content else {
            return None;
        };
        Some(EmbeddingSchema {
            name: self.name.clone(),
            axis: *axis,
            dtype: self.dtype,
            width: *width,
        })
    }

    /// Its entry of a scanned atlas's schema, if it is a graph. `nnz` counts what the file
    /// stores, as a layer's does: an upper bound with repeated entries or a dense matrix.
    pub(crate) fn graph_schema(&self) -> Option<GraphSchema> {
        let nnz = match &self.content {
            Content::Embedding { .. } => return None,
            Content::Sparse { parts, .. } => parts.data.size(),
            Content::DenseGraph { array, .. } => array.size(),
        };
        Some(GraphSchema {
            name: self.name.clone(),
            axis: Axis::Cells,
            dtype: self.dtype,
            nnz,
        })
    }

    /// The member, whole.
    ///
    /// # Errors
    /// `CP-E110` if the file cannot be read, `CP-E120` for an HDF5 filter that is not read,
    /// `CP-E121` for a sparse matrix that breaks the scipy format.
    pub(crate) fn read(&self) -> Result<StoredMember, CytoplexError> {
        match &self.content {
            Content::Embedding {
                axis,
                array,
                rows,
                width,
            } => {
                let count = rows
                    .checked_mul(*width)
                    .and_then(|count| usize::try_from(count).ok())
                    .unwrap_or(usize::MAX);
                let mut values = self.room_for(count)?;
                self.dense_rows(array, *rows, *width, |slab| push(&mut values, slab))?;
                Ok(StoredMember::Embedding(Embedding {
                    name: self.name.clone(),
                    axis: *axis,
                    width: *width,
                    values,
                    pca: None,
                }))
            }
            Content::DenseGraph { array, n_cells } => {
                let mut graph = self.empty_graph();
                self.dense_rows(array, *n_cells, *n_cells, |slab| {
                    for row in slab.chunks_exact(*n_cells as usize) {
                        let mut weights = Vec::new();
                        for (column, &weight) in row.iter().enumerate() {
                            if weight != 0.0 {
                                graph.indices.push(column as u32);
                                weights.push(weight);
                            }
                        }
                        push(&mut graph.weights, &weights);
                        graph.indptr.push(graph.indices.len() as u64);
                    }
                })?;
                Ok(StoredMember::Graph(graph))
            }
            Content::Sparse {
                parts,
                by_column,
                n_cells,
            } => Ok(StoredMember::Graph(self.sparse(
                parts,
                *by_column,
                *n_cells as usize,
            )?)),
        }
    }

    fn no_values(&self) -> FloatValues {
        match self.dtype {
            FloatDtype::Float32 => FloatValues::F32(Vec::new()),
            FloatDtype::Float64 => FloatValues::F64(Vec::new()),
        }
    }

    /// No values, with memory for `count`: the file says how many, so it may be refused.
    fn room_for(&self, count: usize) -> Result<FloatValues, CytoplexError> {
        let mut values = self.no_values();
        let reserved = match &mut values {
            FloatValues::F32(values) => values.try_reserve_exact(count),
            FloatValues::F64(values) => values.try_reserve_exact(count),
        };
        reserved.map_err(|error| self.file.read_error(&self.member, error))?;
        Ok(values)
    }

    fn empty_graph(&self) -> Graph {
        Graph {
            name: self.name.clone(),
            indptr: vec![0],
            indices: Vec::new(),
            weights: self.no_values(),
        }
    }

    /// Give `visit` the `rows` rows of `width` values, some whole rows at a time.
    fn dense_rows(
        &self,
        array: &InputArray,
        rows: u64,
        width: u64,
        mut visit: impl FnMut(&[f64]),
    ) -> Result<(), CytoplexError> {
        let (rows, width) = (rows as usize, width as usize);
        let step = (SLAB_VALUES / width.max(1)).max(1);
        let boolean = array.is_boolean();
        for start in (0..rows).step_by(step) {
            let slab = start..(start + step).min(rows);
            visit(&read_rows(
                self.file,
                &self.member,
                array,
                boolean,
                slab,
                width,
            )?);
        }
        Ok(())
    }

    fn sparse(
        &self,
        parts: &SparseParts,
        by_column: bool,
        n_cells: usize,
    ) -> Result<Graph, CytoplexError> {
        let file = self.file;
        let offsets = read_all::<i64>(file, &parts.member, &parts.indptr)?;
        check_indptr(file, parts, 0, &offsets)?;
        let mut graph = self.empty_graph();
        graph.indptr = offsets.iter().map(|&offset| offset as u64).collect();
        let stored = offsets.last().map_or(0, |&end| end as usize);
        drop(offsets);
        graph.weights = self.room_for(stored)?;
        let reserved = graph.indices.try_reserve_exact(stored);
        reserved.map_err(|error| file.read_error(&self.member, error))?;
        for start in (0..stored).step_by(SLAB_VALUES) {
            let slab = start..(start + SLAB_VALUES).min(stored);
            let indices = read_slice::<i64>(file, &parts.member, &parts.indices, slab.clone())?;
            for (position, index) in slab.clone().zip(indices) {
                graph.indices.push(check_index(file, parts, index, || {
                    format!("entry {position}")
                })?);
            }
            let values = read_values(file, &parts.member, &parts.data, parts.boolean, slab)?;
            push(&mut graph.weights, &values);
        }
        let Graph {
            indptr,
            indices,
            weights,
            ..
        } = &mut graph;
        match weights {
            FloatValues::F32(values) => {
                canonical(indptr, indices, values, by_column, n_cells, parts.boolean);
            }
            FloatValues::F64(values) => {
                canonical(indptr, indices, values, by_column, n_cells, parts.boolean);
            }
        }
        Ok(graph)
    }
}

/// Append `slab` in the dtype of `values`.
#[allow(clippy::cast_possible_truncation)]
fn push(values: &mut FloatValues, slab: &[f64]) {
    match values {
        FloatValues::F32(values) => values.extend(slab.iter().map(|&value| value as f32)),
        FloatValues::F64(values) => values.extend_from_slice(slab),
    }
}

/// Turn a checked square sparse matrix into canonical CSR in place: by row, indices strictly
/// increasing, repeated entries summed (`boolean`: 1 if any is, as scipy's).
fn canonical<T: Copy + Default + PartialEq + AddAssign>(
    indptr: &mut Vec<u64>,
    indices: &mut Vec<u32>,
    values: &mut Vec<T>,
    by_column: bool,
    n_cells: usize,
    boolean: bool,
) {
    if by_column {
        (*indptr, *indices, *values) = by_row(indptr, indices, values, n_cells);
    }
    let mut row_entries: Vec<(u32, T)> = Vec::new();
    // Entries kept so far; never more than were read, so writing them overwrites none
    // that are still to be read.
    let mut kept = 0;
    let mut start = 0;
    for offset in &mut indptr[1..] {
        let end = *offset as usize;
        if indices[start..end].windows(2).all(|pair| pair[0] < pair[1]) {
            if kept != start {
                indices.copy_within(start..end, kept);
                values.copy_within(start..end, kept);
            }
            kept += end - start;
        } else {
            row_entries.clear();
            row_entries.extend((start..end).map(|at| (indices[at], values[at])));
            row_entries.sort_by_key(|(index, _)| *index);
            let first = kept;
            for &(index, value) in &row_entries {
                if kept > first && indices[kept - 1] == index {
                    if !boolean || values[kept - 1] == T::default() {
                        values[kept - 1] += value;
                    }
                } else {
                    indices[kept] = index;
                    values[kept] = value;
                    kept += 1;
                }
            }
        }
        start = end;
        *offset = kept as u64;
    }
    indices.truncate(kept);
    values.truncate(kept);
}

/// The CSR arrays of a CSC matrix, the entries of a row in the order of their columns.
fn by_row<T: Copy + Default>(
    indptr: &[u64],
    rows: &[u32],
    values: &[T],
    n_cells: usize,
) -> (Vec<u64>, Vec<u32>, Vec<T>) {
    let mut out = vec![0_u64; n_cells + 1];
    for &row in rows {
        out[row as usize + 1] += 1;
    }
    for row in 0..n_cells {
        out[row + 1] += out[row];
    }
    let mut next = out.clone();
    let mut columns = vec![0_u32; rows.len()];
    let mut moved = vec![T::default(); rows.len()];
    for (column, pair) in indptr.windows(2).enumerate() {
        for at in pair[0] as usize..pair[1] as usize {
            let place = &mut next[rows[at] as usize];
            columns[*place as usize] = column as u32;
            moved[*place as usize] = values[at];
            *place += 1;
        }
    }
    (out, columns, moved)
}

#[cfg(test)]
mod tests {
    use super::canonical;

    /// The matrix [[0, 5, 0], [2, 0, 0], [1, 0, 0]] with (1, 0) stored as 2.5 and -0.5, a
    /// stored zero at (0, 2), and row 0 out of order.
    #[test]
    fn rows_are_sorted_and_repeats_summed() {
        let mut indptr = vec![0, 2, 4, 5];
        let mut indices = vec![2, 1, 0, 0, 0];
        let mut values = vec![0.0, 5.0, 2.5, -0.5, 1.0];
        canonical(&mut indptr, &mut indices, &mut values, false, 3, false);
        assert_eq!(indptr, [0, 2, 3, 4]);
        assert_eq!(indices, [1, 2, 0, 0]);
        assert_eq!(values, [5.0, 0.0, 2.0, 1.0]);
    }

    /// The same matrix by column.
    #[test]
    fn columns_become_rows() {
        let mut indptr = vec![0, 3, 4, 5];
        let mut indices = vec![2, 1, 1, 0, 0];
        let mut values = vec![1.0, 2.5, -0.5, 5.0, 0.0];
        canonical(&mut indptr, &mut indices, &mut values, true, 3, false);
        assert_eq!(indptr, [0, 2, 3, 4]);
        assert_eq!(indices, [1, 2, 0, 0]);
        assert_eq!(values, [5.0, 0.0, 2.0, 1.0]);
    }

    #[test]
    fn repeated_booleans_stay_one() {
        let (mut indptr, mut indices, mut values) = (vec![0, 2], vec![0, 0], vec![1.0_f32, 1.0]);
        canonical(&mut indptr, &mut indices, &mut values, false, 1, true);
        assert_eq!((indptr, indices, values), (vec![0, 1], vec![0], vec![1.0]));
        let (mut indptr, mut indices, mut values) = (vec![0, 2], vec![0, 0], vec![0.0_f32, 1.0]);
        canonical(&mut indptr, &mut indices, &mut values, false, 1, true);
        assert_eq!((indptr, indices, values), (vec![0, 1], vec![0], vec![1.0]));
    }
}
