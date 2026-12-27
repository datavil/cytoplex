//! The annotated reference store of `transfer_labels` (issue #88): what a plan records of
//! it, and what a run projects new cells with.
//!
//! Does: read what a plan is built on from the store's tables, loadings and provenance
//! ([`label_reference`]), no matrix; and for a run ([`Reference::open`]) check that the
//! store is still that one, read its embedding, labels and loadings, and find how its PCA
//! was centred ([`Reference::projection`]). A store holds no centring, so it is recovered
//! from the reference's own first cell block: the mean difference between its rows times
//! the loadings and its stored coordinates. The same rows then check the projection: unless
//! they land on their stored coordinates, new cells would not either, and the reference is
//! refused. That covers a wrong layer, dropped features or cells and any embedding that is
//! no such PCA. A pass over the whole layer is needed only for the means and deviations of
//! a scaled reference, or for the means of features the new cells do not have.
//! Does not: project the new cells or search (`transfer_labels.rs`), or write anything.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, Axis, ColumnDtype, suggest};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    EmbeddingInput, EmbeddingOrigin, LabelReference, LayerOrigin, Member, OriginSearch, Plan,
    ReferenceScaling, loadings_name,
};
use cytoplex_store::{
    AtlasSource, AxisSelection, CellBlock, CellValues, FloatValues, LayerReader, StoreStorage,
    TableAxis, TileGrid,
};
use polars::prelude::{DataType, StringChunked};
use rayon::prelude::*;

use crate::kernels::KernelValue;
use crate::recipe::provenance_plan;
use crate::reduction::BlockOrderTree;
use crate::run_control::RunControl;
use crate::scale::{ScaleStatistics, clip, fold_moments};
use crate::statistics::FeatureMoments;
use crate::transfer_labels::LayerFacts;

/// The largest root mean square, relative to the component's own, by which the reference's
/// rows may miss their stored coordinates.
///
/// Measured on pbmc3k: 4e-8 for cytoplex's `pca`, 1e-6 for scanpy's, and 2e-3 for a scaled
/// reference that lost 1 cell in 1000 after its PCA, whose deviations are then others.
const LARGEST_RESIDUAL: f64 = 1e-4;

/// As [`LARGEST_RESIDUAL`], relative to the largest component: `float32` coordinates of a
/// component without variation are rounding alone.
const ROUNDING: f64 = 1e-5;

/// Cell blocks of the reference read at once by the pass over its layer (the estimate of
/// cytoplex-plan counts them).
const BLOCKS_IN_FLIGHT: NonZeroUsize = NonZeroUsize::new(4).unwrap();

/// `CP-E225` for the reference at `path`.
pub(crate) fn unusable(path: &str, problem: String, fix: &str) -> CytoplexError {
    CytoplexError::ReferenceUnusable {
        reference: path.to_owned(),
        problem,
        fix: fix.to_owned(),
    }
}

/// What `transfer_labels` records of the store at `path`, whose cell column `label` holds
/// the labels and whose cell embedding `embedding` is a PCA. Its layer is the one the
/// store's own plan says that PCA read; for a store without such a plan it is `layer`,
/// else the one named as the new cells' `query_layer`, else the only one.
///
/// # Errors
/// Those of opening the store; `CP-E131` for one with modalities; `CP-E109` for a label,
/// embedding or layer it does not have; `CP-E215` for a label column that holds no
/// categories, or a `layer` its PCA did not read; `CP-E225` if new cells cannot be projected
/// into it.
pub fn label_reference(
    path: &Path,
    label: &str,
    embedding: &str,
    layer: Option<&str>,
    query_layer: Option<&str>,
) -> Result<LabelReference, CytoplexError> {
    let source = AtlasSource::scan_store(path)?;
    let found = describe(&source, label, embedding, layer, query_layer)?;
    Ok(match source.scanned() {
        Some(stamp) => found.with_version(stamp),
        None => found,
    })
}

/// What the provenance of a store says of the PCA behind an embedding.
enum Recorded {
    Nothing,
    Input(EmbeddingInput),
    /// The PCA read `layer`, which was in the store `gone`, and that cannot be read any more:
    /// it may have been scaled.
    Layer {
        layer: String,
        gone: PathBuf,
    },
    /// New cells cannot be projected into it: why.
    Problem(String),
}

/// The plan that wrote the store a plan scans.
enum Earlier {
    Found(Arc<Plan>),
    /// The store was imported: no plan wrote it.
    Imported,
    /// It is gone, or another store without `wanted` is there now.
    Gone(PathBuf),
}

/// The plan that wrote the store `plan` scans, whose member `wanted` is asked about.
fn earlier_plan(plan: &Plan, wanted: &Member, seen: &mut BTreeSet<PathBuf>) -> Earlier {
    let source = plan.staged_nodes().last().map(|root| root.root().source());
    let path = PathBuf::from(source.unwrap_or_default());
    if !seen.insert(path.clone()) {
        return Earlier::Gone(path);
    }
    let found = AtlasSource::scan_store(&path).and_then(|store| {
        let schema = store.schema()?;
        let has_it = match wanted {
            Member::Layer(name) => schema.layers.iter().any(|layer| layer.name == *name),
            Member::Embedding(name) => schema.embeddings.iter().any(|e| e.name == *name),
            _ => false,
        };
        Ok((has_it, provenance_plan(&store)))
    });
    match found {
        Ok((true, Ok(plan))) => Earlier::Found(plan),
        Ok((true, Err(CytoplexError::NoProvenancePlan { .. }))) => Earlier::Imported,
        _ => Earlier::Gone(path),
    }
}

/// What the store's provenance says the PCA `embedding` was computed from. What the plan that
/// wrote the store found in the store it scanned (a `scale` or a PCA in one run, labels in
/// the next) is searched for in that store's provenance, and so on.
fn recorded_origin(source: &AtlasSource, embedding: &str) -> Result<Recorded, CytoplexError> {
    let mut plan = match provenance_plan(source) {
        Ok(plan) => plan,
        Err(CytoplexError::NoProvenancePlan { .. }) => return Ok(Recorded::Nothing),
        Err(error) => return Err(error),
    };
    let mut search = OriginSearch::new(embedding);
    let mut seen = BTreeSet::from([source.path().to_path_buf()]);
    loop {
        match search.through(&plan) {
            Some(EmbeddingOrigin::NotRecorded) => return Ok(Recorded::Nothing),
            Some(EmbeddingOrigin::Pca(input)) => return Ok(Recorded::Input(input)),
            Some(EmbeddingOrigin::NotProjectable(why)) => return Ok(Recorded::Problem(why)),
            None => {}
        }
        let layer = search.layer().map(str::to_owned);
        plan = match (earlier_plan(&plan, &search.wanted(), &mut seen), layer) {
            (Earlier::Found(plan), _) => plan,
            (Earlier::Imported | Earlier::Gone(_), None) => return Ok(Recorded::Nothing),
            (Earlier::Imported, Some(layer)) => {
                return Ok(Recorded::Input(EmbeddingInput {
                    layer,
                    scaling: None,
                }));
            }
            (Earlier::Gone(gone), Some(layer)) => return Ok(Recorded::Layer { layer, gone }),
        };
    }
}

/// Refuse a `layer` of the new cells in `plan` that a step fitted to them, in this plan or in
/// one that wrote a store before it.
///
/// # Errors
/// `CP-E215`.
pub fn check_layer_of_new_cells(plan: &Arc<Plan>, layer: &str) -> Result<(), CytoplexError> {
    let wanted = Member::Layer(layer.to_owned());
    let mut seen = BTreeSet::new();
    let mut plan = plan.recorded()?;
    loop {
        match plan.layer_origin(layer)? {
            LayerOrigin::Fitted(by) => return Err(Plan::layer_fitted_to_new_cells(layer, &by)),
            LayerOrigin::CellByCell => return Ok(()),
            LayerOrigin::InStore => {}
        }
        match earlier_plan(&plan, &wanted, &mut seen) {
            Earlier::Found(earlier) => plan = earlier,
            Earlier::Imported | Earlier::Gone(_) => return Ok(()),
        }
    }
}

fn describe(
    source: &AtlasSource,
    label: &str,
    embedding: &str,
    layer: Option<&str>,
    query_layer: Option<&str>,
) -> Result<LabelReference, CytoplexError> {
    let path = source.path().display().to_string();
    if source.h5ad().is_some() {
        return Err(unusable(
            &path,
            "it is an AnnData file or folder, and only a cytoplex store can be a reference"
                .to_owned(),
            "convert it with cytoplex.convert(...) and pass the store",
        ));
    }
    let schema = source.schema()?;
    schema.check_one_matrix(&path)?;
    let categories = categories(source, &schema, &path, label)?;
    let missing = |kind: &str, name: &str, names: Vec<&str>| CytoplexError::MissingMember {
        kind: kind.to_owned(),
        name: name.to_owned(),
        store: path.clone(),
        suggestions: suggest(name, names).into(),
    };
    let width_of = |name: &str, axis: Axis| {
        let mut embeddings = schema.embeddings.iter();
        embeddings
            .find(|member| member.name == name && member.axis == axis)
            .map(|member| member.width)
    };
    let Some(width) = width_of(embedding, Axis::Cells) else {
        let of_cells = schema.embeddings.iter().filter(|m| m.axis == Axis::Cells);
        let names = of_cells.map(|member| member.name.as_str()).collect();
        return Err(missing("cell embedding", embedding, names));
    };
    // AnnData's name for the loadings of `X_pca` is `PCs`, which an import keeps.
    let own = loadings_name(embedding);
    let loadings = [Some(own.as_str()), (embedding == "X_pca").then_some("PCs")]
        .into_iter()
        .flatten()
        .find(|name| width_of(name, Axis::Features) == Some(width))
        .ok_or_else(|| {
            unusable(
                &path,
                format!(
                    "it has no loadings of '{embedding}': no feature embedding '{own}' with \
                     {width} components"
                ),
                "run pca on it and write the store again: pca stores its loadings",
            )
        })?;

    let recorded = match recorded_origin(source, embedding)? {
        Recorded::Nothing => None,
        Recorded::Input(input) => Some(input),
        // Named by the user, or by a plan built while the earlier store was there.
        Recorded::Layer { layer: read, .. } if layer.is_some() => Some(EmbeddingInput {
            layer: read,
            scaling: None,
        }),
        Recorded::Layer { layer: read, gone } => {
            return Err(unusable(
                &path,
                format!(
                    "its pca read the layer '{read}', and whether that was scaled is recorded in \
                     '{}', which is no longer there",
                    gone.display()
                ),
                &format!(
                    "pass reference_layer='{read}' if that layer was normalized cell by cell and \
                     not scaled; else run scale and pca on the reference again"
                ),
            ));
        }
        Recorded::Problem(problem) => {
            return Err(unusable(
                &path,
                problem,
                "write it again with a pca of a layer that is normalized cell by cell (such as \
                 normalize_total().log1p()) or of its scale(), and keep that layer",
            ));
        }
    };
    let has_layer = |name: &str| schema.layers.iter().any(|layer| layer.name == name);
    let layer_names = || schema.layers.iter().map(|layer| layer.name.as_str());
    if let Some(layer) = layer
        && !has_layer(layer)
    {
        return Err(missing("layer", layer, layer_names().collect()));
    }
    let (layer, scaling) = match (recorded, layer) {
        (Some(input), Some(layer)) if input.layer != layer => {
            return Err(CytoplexError::InvalidArgument {
                function: "transfer_labels".to_owned(),
                parameter: "reference_layer".to_owned(),
                value: format!("'{layer}'"),
                problem: format!("the reference's pca was computed from '{}'", input.layer),
                accepted: format!("'{}' or None", input.layer),
            });
        }
        (Some(input), _) => {
            if !has_layer(&input.layer) {
                return Err(unusable(
                    &path,
                    format!("it has no layer '{}', which its pca read", input.layer),
                    "write it again with that layer in it",
                ));
            }
            (input.layer, input.scaling)
        }
        (None, Some(layer)) => (layer.to_owned(), None),
        (None, None) => {
            let same = query_layer.filter(|name| has_layer(name));
            let only = || match schema.layers.as_slice() {
                [layer] => Some(layer.name.as_str()),
                _ => None,
            };
            let Some(layer) = same.or_else(only) else {
                let names: Vec<String> = layer_names().map(|name| format!("'{name}'")).collect();
                return Err(unusable(
                    &path,
                    format!(
                        "it does not record which layer its pca read (it has {})",
                        if names.is_empty() {
                            "none".to_owned()
                        } else {
                            names.join(", ")
                        }
                    ),
                    "pass that layer's name as reference_layer",
                ));
            };
            (layer.to_owned(), None)
        }
    };

    let values = source.embedding(loadings)?.values;
    let n_components = usize::try_from(width).unwrap_or(usize::MAX);
    let used: Vec<bool> = match &values {
        FloatValues::F32(values) => used_features(values, n_components),
        FloatValues::F64(values) => used_features(values, n_components),
    };
    let ids = source.ids(TableAxis::Features, schema.n_features)?;
    let features: Vec<String> = ids
        .into_iter()
        .zip(used)
        .filter_map(|(id, used)| used.then_some(id))
        .collect();
    if features.is_empty() || schema.n_cells == 0 {
        return Err(unusable(
            &path,
            format!("it has no cells, or its loadings '{loadings}' are all 0"),
            "pass a store with cells and a pca of them",
        ));
    }
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
    let blocks = source.layer_reader(&layer, grid)?.cell_block_entries();
    let of_layer = schema.layers.iter().find(|member| member.name == layer);
    let nnz = of_layer.map_or(0, |layer| layer.nnz);
    Ok(LabelReference::new(
        path,
        schema.n_cells,
        schema.n_features,
        (label.to_owned(), categories),
        (embedding.to_owned(), loadings.to_owned(), width),
        (layer, scaling),
        features,
        blocks.map_or(nnz, |blocks| blocks.into_iter().max().unwrap_or(0)),
    ))
}

/// The categories of the reference's cell column `label`.
fn categories(
    source: &AtlasSource,
    schema: &AtlasSchema,
    path: &str,
    label: &str,
) -> Result<Vec<String>, CytoplexError> {
    let columns = &schema.cells.columns;
    let Some(column) = columns.iter().find(|column| column.name == label) else {
        let names = columns.iter().map(|column| column.name.as_str());
        return Err(CytoplexError::MissingMember {
            kind: "cell column".to_owned(),
            name: label.to_owned(),
            store: path.to_owned(),
            suggestions: suggest(label, names).into(),
        });
    };
    if !matches!(column.dtype, ColumnDtype::Enum { .. }) {
        return Err(CytoplexError::InvalidArgument {
            function: "transfer_labels".to_owned(),
            parameter: "label".to_owned(),
            value: format!("'{label}'"),
            problem: format!(
                "the reference's column holds {} values",
                column.dtype.name()
            ),
            accepted: "a text or categorical cell column of the reference".to_owned(),
        });
    }
    let column = source.table_column(TableAxis::Cells, label, schema.n_cells)?;
    let names: Vec<String> = match column.dtype() {
        DataType::Enum(categories, _) => (categories.categories().values_iter())
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    };
    if names.is_empty() || column.null_count() == column.len() {
        return Err(unusable(
            path,
            format!("none of its cells has a label in '{label}'"),
            "pass another cell column as label",
        ));
    }
    Ok(names)
}

/// Which rows of `loadings` hold a value other than 0 (a NaN is one: it is refused when the
/// run reads them).
fn used_features<T: Copy + Default + PartialEq>(loadings: &[T], width: usize) -> Vec<bool> {
    loadings
        .chunks_exact(width.max(1))
        .map(|row| row.iter().any(|value| *value != T::default()))
        .collect()
}

/// A reference opened for a run.
#[derive(Debug)]
pub(crate) struct Reference {
    source: AtlasSource,
    schema: AtlasSchema,
    pub(crate) recorded: Arc<LabelReference>,
    pub(crate) width: usize,
    /// Its cells in the PCA, row-major.
    pub(crate) embedding: Vec<f32>,
    /// Each cell's label, a position in the recorded categories, or `None`.
    pub(crate) labels: Vec<Option<u32>>,
    loadings: Vec<f64>,
    ids: Vec<String>,
}

/// How new cells are projected into the reference's PCA.
#[derive(Debug)]
pub(crate) struct Projection {
    /// The row of `transforms` and `loadings` of each feature of the new cells, or
    /// [`NOT_USED`].
    pub(crate) places: Vec<u32>,
    pub(crate) transforms: Vec<Transform>,
    /// `width` loadings a used feature.
    pub(crate) loadings: Vec<f64>,
    /// The coordinates of a cell without values.
    pub(crate) of_zeros: Vec<f64>,
    /// The IDs of the reference's PCA features the new cells do not have.
    pub(crate) missing: Vec<String>,
    /// What the reference's layer holds.
    pub(crate) facts: LayerFacts,
}

/// A feature of the new cells the reference's PCA does not use.
pub(crate) const NOT_USED: u32 = u32::MAX;

/// The reference's `scale` of one feature.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Transform {
    mean: f64,
    deviation: f64,
    scaling: Option<ReferenceScaling>,
}

impl Transform {
    /// The value the PCA was computed on for the value `x` of the layer: as `scale` writes it,
    /// in `float32`.
    pub(crate) fn apply(&self, x: f64) -> f64 {
        let Some(scaling) = self.scaling else {
            return x;
        };
        let centre = if scaling.zero_center { self.mean } else { 0.0 };
        let scaled = clip(
            (x - centre) / self.deviation,
            scaling.max_value,
            scaling.zero_center,
        );
        f64::from(scaled as f32)
    }
}

impl Reference {
    /// The reference `recorded` in a plan, if the store is still the one it describes.
    ///
    /// # Errors
    /// `CP-E127` if it is another; those of reading it; `CP-E225` for coordinates or
    /// loadings that are not finite.
    pub(crate) fn open(recorded: &Arc<LabelReference>) -> Result<Self, CytoplexError> {
        let source = AtlasSource::new(recorded.path.as_str(), None);
        let version = recorded.version(|| source.stamp().ok());
        let source = source.with_scanned(version);
        let now = describe(
            &source,
            &recorded.label,
            &recorded.embedding,
            Some(&recorded.layer),
            None,
        );
        let same = match now {
            // An earlier store that says how the PCA was scaled may be gone by now; whether
            // the recorded scaling is right is checked with the projection.
            Ok(mut now) => {
                now.scaling = recorded.scaling;
                now == **recorded
            }
            // The store says that its PCA read another layer than the recorded one.
            Err(CytoplexError::InvalidArgument { .. }) => false,
            Err(error) => return Err(error),
        };
        if !same {
            return Err(CytoplexError::StoreChanged {
                store: recorded.path.clone(),
                problem: "it is not the reference store the plan was built on: its label, \
                          features or pca are others"
                    .to_owned(),
            });
        }
        let schema = source.schema()?;
        let labels = source.table_column(TableAxis::Cells, &recorded.label, schema.n_cells)?;
        let labels = codes(&labels, &recorded.categories, &recorded.path)?;
        let embedding = match source.embedding(&recorded.embedding)?.values {
            FloatValues::F32(values) => values,
            // cytoplex's own coordinates are float32, and so are the new cells'.
            #[allow(clippy::cast_possible_truncation)]
            FloatValues::F64(values) => values.into_iter().map(|value| value as f32).collect(),
        };
        let loadings: Vec<f64> = match source.embedding(&recorded.loadings)?.values {
            FloatValues::F32(values) => values.into_iter().map(f64::from).collect(),
            FloatValues::F64(values) => values,
        };
        if !embedding.iter().all(|value| value.is_finite())
            || !loadings.iter().all(|value| value.is_finite())
        {
            return Err(unusable(
                &recorded.path,
                format!(
                    "'{}' or '{}' holds a value that is not finite",
                    recorded.embedding, recorded.loadings
                ),
                "run pca on it again",
            ));
        }
        let ids = source.ids(TableAxis::Features, schema.n_features)?;
        Ok(Self {
            width: usize::try_from(recorded.width).unwrap_or(usize::MAX),
            recorded: Arc::clone(recorded),
            source,
            schema,
            embedding,
            labels,
            loadings,
            ids,
        })
    }

    /// The projection of cells over the features `ids`, at least `min_overlap` of the
    /// reference's features (on the current rayon pool).
    ///
    /// # Errors
    /// `CP-E224` for too few features; `CP-E225` if the reference's own cells do not land on
    /// their coordinates; `CP-E503` if the run was cancelled; those of reading the layer.
    pub(crate) fn projection(
        &self,
        ids: &[String],
        min_overlap: f64,
        control: &RunControl,
    ) -> Result<Projection, CytoplexError> {
        let width = self.width;
        let recorded = &self.recorded;
        let positions: std::collections::HashMap<&str, usize> = ids
            .iter()
            .enumerate()
            .map(|(position, id)| (id.as_str(), position))
            .collect();
        recorded.check_overlap(min_overlap, |id| positions.contains_key(id))?;

        let grid = TileGrid::new(
            self.schema.n_cells,
            self.schema.n_features,
            self.schema.tiling,
        )?;
        let reader = self.source.layer_reader(&recorded.layer, grid)?;
        let lacks_some = recorded
            .features
            .iter()
            .any(|id| !positions.contains_key(id.as_str()));
        let transforms = if recorded.scaling.is_some() || lacks_some {
            let moments = self.moments(&reader, control)?;
            let found = ScaleStatistics::from_moments(&moments);
            let of_features = found.means().iter().zip(found.standard_deviations());
            of_features
                .map(|(&mean, &deviation)| Transform {
                    mean,
                    deviation,
                    scaling: recorded.scaling,
                })
                .collect()
        } else {
            let as_it_is = Transform {
                mean: 0.0,
                deviation: 1.0,
                scaling: None,
            };
            vec![as_it_is; self.ids.len()]
        };

        let (offset, facts) = self.centring(&reader, &transforms)?;
        let mut projection = Projection {
            places: vec![NOT_USED; ids.len()],
            transforms: Vec::new(),
            loadings: Vec::new(),
            of_zeros: offset.iter().map(|value| -value).collect(),
            missing: Vec::new(),
            facts,
        };
        for ((id, transform), row) in self
            .ids
            .iter()
            .zip(&transforms)
            .zip(self.loadings.chunks_exact(width))
        {
            if row.iter().all(|&loading| loading == 0.0) {
                continue;
            }
            // A feature the new cells lack counts as its mean.
            let value = if let Some(&position) = positions.get(id.as_str()) {
                projection.places[position] = projection.transforms.len() as u32;
                projection.transforms.push(*transform);
                projection.loadings.extend_from_slice(row);
                transform.apply(0.0)
            } else {
                projection.missing.push(id.clone());
                transform.apply(transform.mean)
            };
            for (sum, loading) in projection.of_zeros.iter_mut().zip(row) {
                *sum += value * loading;
            }
        }
        self.source.check_scanned()?;
        Ok(projection)
    }

    /// The moments of every feature of the layer over all cells, summed as `scale` sums them:
    /// the same bits.
    fn moments(
        &self,
        reader: &LayerReader<StoreStorage>,
        control: &RunControl,
    ) -> Result<FeatureMoments, CytoplexError> {
        let n_features = self.ids.len();
        let mut tree = BlockOrderTree::new(|mut left: FeatureMoments, right| {
            left.combine(&right);
            left
        });
        let mut blocks =
            reader.cell_blocks(&AxisSelection::All, &AxisSelection::All, BLOCKS_IN_FLIGHT)?;
        loop {
            control.check()?;
            let window = (&mut blocks)
                .take(BLOCKS_IN_FLIGHT.get())
                .collect::<Result<Vec<_>, _>>()?;
            if window.is_empty() {
                break;
            }
            let leaves = window
                .into_par_iter()
                .map(|selected| {
                    let mut leaf = FeatureMoments::new(n_features, false);
                    fold_moments(&mut leaf, &selected.block)?;
                    Ok(leaf)
                })
                .collect::<Result<Vec<_>, CytoplexError>>()?;
            for leaf in leaves {
                tree.push(leaf);
            }
        }
        Ok(tree
            .finish()
            .unwrap_or_else(|| FeatureMoments::new(n_features, false)))
    }

    /// What the PCA subtracted from the products of rows and loadings, from the first cell
    /// block, and what that block holds.
    fn centring(
        &self,
        reader: &LayerReader<StoreStorage>,
        transforms: &[Transform],
    ) -> Result<(Vec<f64>, LayerFacts), CytoplexError> {
        let width = self.width;
        let cells = self.schema.n_cells.min(self.schema.tiling.cell_block_size);
        let first = AxisSelection::Range(0..cells);
        let mut facts = LayerFacts::default();
        let mut products: Vec<f64> = Vec::new();
        for selected in reader.cell_blocks(&first, &AxisSelection::All, NonZeroUsize::MIN)? {
            let block = selected?.block;
            facts.combine(&LayerFacts::of(&block));
            products.extend(match block.data() {
                CellValues::F32(values) => self.products(&block, values, transforms),
                CellValues::U32(values) => self.products(&block, values, transforms),
            });
        }
        if facts.has_negative {
            return Err(unusable(
                &self.recorded.path,
                format!(
                    "its layer '{}' holds negative values: they were scaled or otherwise fitted \
                     to its own cells, so new cells have no such values",
                    self.recorded.layer
                ),
                "run pca in it on a layer that is normalized cell by cell (such as \
                 normalize_total().log1p()) or on its scale(), and write it with that layer",
            ));
        }
        let rows = products.len() / width;
        let mut offset = vec![0.0; width];
        for (products, stored) in products
            .chunks_exact(width)
            .zip(self.embedding.chunks_exact(width))
        {
            for ((sum, product), &stored) in offset.iter_mut().zip(products).zip(stored) {
                *sum += product - f64::from(stored);
            }
        }
        for sum in &mut offset {
            *sum /= rows as f64;
        }
        // The root mean squares of what is left, and of the coordinates.
        let (mut left, mut size) = (vec![0.0; width], vec![0.0; width]);
        for (products, stored) in products
            .chunks_exact(width)
            .zip(self.embedding.chunks_exact(width))
        {
            for component in 0..width {
                let stored = f64::from(stored[component]);
                left[component] += (products[component] - stored - offset[component]).powi(2);
                size[component] += stored.powi(2);
            }
        }
        let mean_root = |sum: &f64| (sum / rows as f64).sqrt();
        let largest = size.iter().map(mean_root).fold(0.0, f64::max);
        let missed = left.iter().zip(&size).position(|(left, size)| {
            let allowed = (LARGEST_RESIDUAL * mean_root(size)).max(ROUNDING * largest);
            let miss = mean_root(left);
            miss.is_nan() || miss > allowed
        });
        if let Some(component) = missed {
            let scaled = if self.recorded.scaling.is_some() {
                ", scaled,"
            } else {
                ""
            };
            return Err(unusable(
                &self.recorded.path,
                format!(
                    "its layer '{}'{scaled} times the loadings '{}' does not give its embedding \
                     '{}' (component {} is off by {:.3}%), so the pca was not computed \
                     on that layer, or its layer, features or cells changed since",
                    self.recorded.layer,
                    self.recorded.loadings,
                    self.recorded.embedding,
                    component + 1,
                    100.0 * mean_root(&left[component]) / mean_root(&size[component])
                ),
                "run pca on it again and write the store with the layer that pca reads, or name \
                 that layer with reference_layer",
            ));
        }
        Ok((offset, facts))
    }

    /// Each row of `block` times the loadings, before centring.
    fn products<T: KernelValue + Sync>(
        &self,
        block: &CellBlock,
        values: &[T],
        transforms: &[Transform],
    ) -> Vec<f64> {
        let width = self.width;
        let zeros: Vec<f64> = transforms.iter().map(|each| each.apply(0.0)).collect();
        let mut of_zeros = vec![0.0; width];
        for (zero, row) in zeros.iter().zip(self.loadings.chunks_exact(width)) {
            for (sum, loading) in of_zeros.iter_mut().zip(row) {
                *sum += zero * loading;
            }
        }
        block
            .indptr()
            .par_windows(2)
            .flat_map_iter(|bounds| {
                let entries = bounds[0] as usize..bounds[1] as usize;
                let mut row = of_zeros.clone();
                for (&feature, value) in block.indices()[entries.clone()]
                    .iter()
                    .zip(&values[entries])
                {
                    let feature = feature as usize;
                    let added = transforms[feature].apply(value.to_f64()) - zeros[feature];
                    let loadings = &self.loadings[feature * width..(feature + 1) * width];
                    for (sum, loading) in row.iter_mut().zip(loadings) {
                        *sum += added * loading;
                    }
                }
                row
            })
            .collect()
    }
}

/// Each value of the column `labels` as a position in `categories`.
fn codes(
    labels: &polars::prelude::Column,
    categories: &[String],
    path: &str,
) -> Result<Vec<Option<u32>>, CytoplexError> {
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: format!("{path}/cells.parquet"),
        problem,
    };
    let positions: std::collections::HashMap<&str, u32> = categories
        .iter()
        .zip(0..)
        .map(|(name, position)| (name.as_str(), position))
        .collect();
    let text = labels
        .as_materialized_series()
        .cast(&DataType::String)
        .map_err(|error| corrupt(error.to_string()))?;
    let text: &StringChunked = text.str().map_err(|error| corrupt(error.to_string()))?;
    Ok(text
        .iter()
        .map(|label| label.and_then(|label| positions.get(label).copied()))
        .collect())
}
