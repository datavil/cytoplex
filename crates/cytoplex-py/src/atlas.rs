//! The Python `Atlas`: an immutable lazy plan (task 3.2), and the private `scan` that
//! builds one.
//!
//! Does: wrap an `Arc<cytoplex_plan::Plan>` in a frozen pyclass whose every method returns a
//! new `Atlas` (R2); resolve an expression's names against the plan (task 3.5); build
//! the root plan from a store's `schema.json` and the `feature_id` column of its feature
//! table; hand out the read-only handles (task 3.6; the accessors are 7.3's, taken early);
//! the chain methods (task 7.2: filters, selections, columns, the algorithms of 6.x, and
//! the terminals `collect` and `sink_zarr`, and `sink_h5ad`, task 7.3); write the
//! plan JSON (`to_json`) and read it back (`from_json`, task 4.3); run the plan to
//! nowhere (`_execute`, task 5.7's private hook: GIL, progress, cancel).
//! Does not: read the matrix outside the terminals (R1); hold any state besides the plan
//! and the temporary store a `collect()` wrote (R7); expose `__getitem__`, `.X`, `obs` or
//! `var` (R4). `scan` is exported as `cytoplex.scan` (7.1).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use cytoplex_algo::{Deseq2, ExpressionTrend, FilterByExpression, Propeller, RankGenesGroups};
use cytoplex_core::{Axis, CellExpr, FeatureIds, H5adScan, OnDuplicateIds};
use cytoplex_error::CytoplexError;
use cytoplex_exec::SinkMode;
use cytoplex_plan::{
    AggregateHow, AmbientRna, AnnotateCellTypes, CellCycle, CellTypeModel, ChainStep, Cluster,
    ClusterMethod, CountTarget, DeviceRequest, Diffmap, Dpt, Dsb, Explain, HarmonyIntegrate, Lsi,
    Metacells, ModalityEmbedding, Neighbors, PearsonResiduals, PhysicalOptions, Plan, RestrictTo,
    SampleSize, ScoreGeneSets, ScoreGenes, Scrublet, Tfidf, TransferLabels, Tsne, Umap, Velocity,
    VelocityMoments, WeightedNeighbors, one_of,
};
use cytoplex_store::{AtlasSource, CellTypistModel, StoreLayout};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyString, PyTuple};
use pyo3::{IntoPyObjectExt, PyAny};
use pyo3_stub_gen::derive::*;

use crate::data_access::{self, RunArgs};
use crate::errors::to_py_err;
use crate::expr::{AnyExpr, PyCellExpr, PyFeatureExpr, SidedExpr, axis_argument};
use crate::handles::{PyEmbedding, PyGraph, PyMatrix, PyTable};
use crate::images::PyTissueImage;
use crate::pca_features::{PcaFeatures, VelocityFeatures};
use crate::run::run_plan;
use crate::{
    ambient_profile, chain, deseq2, differential_abundance, differential_expression_along, dsb,
    gene_network, handoff, join_frame, paga, rank_genes, terminal,
};

/// A lazy, immutable plan over a cytoplex store.
///
/// An ``Atlas`` records what to compute; it reads no matrix data. Every method returns
/// a new ``Atlas`` and leaves the one it was called on unchanged (R2), so an ``Atlas``
/// can be shared and reused freely. Plans built from one another share their common
/// part; nothing is copied.
///
/// Examples
/// --------
/// >>> atlas = scan(store)
/// >>> counts = atlas.with_default_layer("counts")
/// >>> print(atlas)
/// SCAN "..." (2 cells x 3 features)
/// >>> atlas
/// Atlas  2 cells × 3 features
/// ├─ cells
/// │  └─ cell_id       String
/// ├─ features
/// │  ├─ feature_id    String
/// │  ├─ symbol        Enum
/// │  └─ feature_type  Enum
/// ├─ layers
/// │  └─ counts        uint32
/// └─ plan  scan
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "Atlas")]
pub struct Atlas {
    plan: Arc<Plan>,
    /// The temporary store a `collect()` wrote and this plan scans: deleted when the
    /// last `Atlas` holding it is dropped. `None` for any other plan.
    collected: Option<Arc<tempfile::TempDir>>,
}

impl Atlas {
    /// The plan. A collected one's temporary store lives as long as this atlas.
    pub(crate) fn plan(&self) -> &Arc<Plan> {
        &self.plan
    }

    /// A new `Atlas` with `plan`, built on this one (it keeps the collected store
    /// alive), or the plan's error as a Python exception.
    fn derive(&self, py: Python<'_>, plan: Result<Arc<Plan>, CytoplexError>) -> PyResult<Self> {
        plan.map(|plan| Self {
            plan,
            collected: self.collected.clone(),
        })
        .map_err(|error| to_py_err(py, &error))
    }

    /// `leiden` and `louvain`: one clustering node.
    #[allow(clippy::too_many_arguments)] // the two methods' parameters
    fn cluster(
        &self,
        py: Python<'_>,
        method: ClusterMethod,
        graph: &str,
        resolution: Option<&Bound<'_, PyAny>>,
        n_iterations: Option<u64>,
        seed: &Bound<'_, PyAny>,
        into: Option<&str>,
        restrict_to: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let name = method.name();
        let restrict_to = restrict_to
            .map(|value| chain::column_and_groups(py, name, "restrict_to", value))
            .transpose()?
            .map(|(column, groups)| RestrictTo { column, groups });
        let step = match (method, &restrict_to) {
            (ClusterMethod::Leiden, None) => ChainStep::Leiden,
            (ClusterMethod::Leiden, Some(_)) => ChainStep::LeidenRestricted,
            (ClusterMethod::Louvain, None) => ChainStep::Louvain,
            (ClusterMethod::Louvain, Some(_)) => ChainStep::LouvainRestricted,
        };
        let into =
            (self.plan.into_or_default(step, into)).map_err(|error| to_py_err(py, &error))?;
        let parameters = Cluster {
            method,
            graph: graph.to_owned(),
            resolution: chain::optional_float(py, name, "resolution", resolution)?.unwrap_or(1.0),
            n_iterations,
            seed: chain::integer(py, name, "seed", seed, 0)?,
            into,
            restrict_to,
        };
        self.derive(py, self.plan.cluster(parameters))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Atlas {
    /// Set the layer that short feature names refer to.
    ///
    /// Parameters
    /// ----------
    /// layer : str
    ///     Name of a layer of the store, as stored (case-sensitive).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: the store has no layer named ``layer``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store)
    /// >>> print(atlas.with_default_layer("counts"))
    /// WITH_DEFAULT_LAYER "counts"
    /// SCAN "..." (2 cells x 3 features)
    fn with_default_layer(&self, py: Python<'_>, layer: &str) -> PyResult<Self> {
        self.derive(py, self.plan.with_default_layer(layer))
    }

    /// The layer ``with_default_layer`` set, or ``None`` (a property).
    ///
    /// Without that step it is the layer the scanned store records: the one its names were
    /// read from when it was written. It holds until a step writes a layer: names then follow
    /// that step, as they do in one unbroken plan. A step that reads a matrix never takes it:
    /// such a step needs ``layer=`` or ``with_default_layer`` after a scan.
    ///
    /// ``col("CD3E")`` reads a feature from it. Steps that take ``layer=None``
    /// (``normalize_total``, ``pca``, ``rank_genes_groups``, ...) read the layer the
    /// latest step wrote first, and this one only when no step wrote one: pass
    /// ``layer=`` to make both read the same.
    ///
    /// Returns
    /// -------
    /// str or None
    ///     The name of the layer. Nothing is read from the store.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store)
    /// >>> atlas.default_layer is None
    /// True
    /// >>> atlas.with_default_layer("counts").normalize_total(1e4).log1p().default_layer
    /// 'counts'
    #[getter]
    fn default_layer(&self) -> Option<&str> {
        self.plan.default_layer()
    }

    /// The names of the plan's layers, in stored order, then those its steps add.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list. Nothing is read from the store and nothing is run.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layers
    /// ['counts']
    /// >>> scan(store).normalize_total(1e4, layer="counts").log1p().layers
    /// ['counts', 'normalized', 'log1p']
    #[getter]
    fn layers(&self) -> Vec<String> {
        (self.plan.schema().layers.iter())
            .map(|layer| layer.name.clone())
            .collect()
    }

    /// The names of the plan's embeddings, cell and feature ones alike (each one's axis is
    /// in :meth:`schema`), in stored order, then those its steps add.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list. Nothing is read from the store and nothing is run.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).normalize_total(1e4, layer="counts").log1p().pca(seed=0).embeddings
    /// ['X_pca', 'X_pca_loadings']
    #[getter]
    fn embeddings(&self) -> Vec<String> {
        (self.plan.schema().embeddings.iter())
            .map(|embedding| embedding.name.clone())
            .collect()
    }

    /// The names of the plan's cell graphs, in stored order, then those its steps add.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list. Nothing is read from the store and nothing is run.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).graphs
    /// []
    #[getter]
    fn graphs(&self) -> Vec<String> {
        (self.plan.schema().graphs.iter())
            .map(|graph| graph.name.clone())
            .collect()
    }

    /// The names of the atlas's tissue images, by library: the tissue section they are of.
    ///
    /// ``image(name)`` reads one. No step changes images: a filtered atlas has all of them, but
    /// an aggregated one, whose rows are groups, has none.
    ///
    /// Returns
    /// -------
    /// dict of str to list of str
    ///     A new dict; reads no pixels. A library of which only scale factors are known has an
    ///     empty list, and an atlas without images gives an empty dict.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).images
    /// {'section_1': ['hires', 'lowres']}
    /// >>> scan(store).images
    /// {}
    #[getter]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, builtins.list[builtins.str]]", imports = ("builtins",)))]
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::images::image_names(py, self.plan.schema())
    }

    /// The names of the modalities of a store with several, in the store's order.
    ///
    /// Such an atlas is the joint level of the store: the cells of all modalities with the
    /// columns, embeddings and graphs they share. It has no features and no layers;
    /// ``modality(name)`` gives the atlas of one modality, which has.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list; reads no data. Empty for any other store, whose one matrix has no name,
    ///     and for the atlas of one modality.
    ///
    /// Examples
    /// --------
    /// >>> scan(multimodal_store).modalities
    /// ['rna', 'protein']
    /// >>> scan(store).modalities
    /// []
    #[getter]
    fn modalities(&self) -> Vec<String> {
        self.plan.schema().modality_names()
    }

    /// The number of cells and features, ``(n_cells, n_features)``, as the plan knows them
    /// without reading data.
    ///
    /// Returns
    /// -------
    /// tuple of (int, int)
    ///     A new tuple. Nothing is read from the store and nothing is run.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E221``: the plan filters cells or features, so only an upper bound of
    ///     their number is known before it runs; ``count_cells()`` and
    ///     ``count_features()`` run it and count.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).shape
    /// (2, 3)
    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<(u64, u64)> {
        let schema = self.plan.output_schema();
        let size = |axis: cytoplex_core::Axis, word: &str, counter: &str| {
            schema.axis_len(axis).ok_or_else(|| {
                let error = CytoplexError::SizeNeedsRun {
                    axis: word.to_owned(),
                    bound: schema.axis_len_bound(axis),
                    counter: counter.to_owned(),
                };
                to_py_err(py, &error)
            })
        };
        Ok((
            size(cytoplex_core::Axis::Cells, "cells", "count_cells")?,
            size(cytoplex_core::Axis::Features, "features", "count_features")?,
        ))
    }

    /// Resolve the names in an expression against this plan (R6).
    ///
    /// Every ``col(...)`` name becomes the one column, feature or embedding component
    /// it names; every feature or cell read without a ``layer`` gets the plan's default
    /// layer; every column, feature, layer and embedding name is checked against the
    /// store's schema and feature IDs as read when the plan was built; every column gets
    /// its dtype from the schema, and the operations on it are checked again. The
    /// result names everything in full, so it keeps its meaning whatever is added to
    /// the store or the plan later. Full names are ``meta:<column>``,
    /// ``<layer>:<feature_id>`` and ``<embedding>:<component>``; a name that matches more
    /// than one of them is an error, never a guess.
    ///
    /// Parameters
    /// ----------
    /// expression : CellExpr, FeatureExpr or ColExpr
    ///     The expression to resolve.
    /// axis : {"cells", "features"} or None, default=None
    ///     The axis a ``ColExpr`` runs over, as ``filter`` takes it.
    ///
    /// Returns
    /// -------
    /// CellExpr or FeatureExpr
    ///     A new expression of the same axis (for a ``ColExpr``, of ``axis`` or the one its
    ///     names are found on); ``expression`` is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E201``: a ``col(...)`` name matches more than one thing on its axis.
    ///     ``CP-E222``: it means something on both axes, and ``axis`` is not given.
    ///     ``CP-E210``: a name matches nothing, or a cell ID is empty.
    ///     ``CP-E211``: a feature or cell is read from the default layer, and the plan has
    ///     none.
    /// MissingMemberError
    ///     ``CP-E109``: a layer or embedding is not in the store.
    /// ExpressionError
    ///     ``CP-E205``: a column's stored dtype does not fit an operation on it.
    /// RemovedFeatureError
    ///     ``CP-E203``: a feature read names a feature removed earlier in the plan.
    /// StaleColumnError
    ///     ``CP-E301``: a stored derived cell column (its ``schema.json`` entry records
    ///     ``lineage``) is read after a feature ``filter``; read
    ///     ``cell_column(name).recompute()`` instead.
    /// LineageError
    ///     ``CP-E302``: a ``.recompute()`` names a column that records no lineage.
    /// AxisError
    ///     ``CP-E202``, ``CP-E223``: as ``filter``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_default_layer("counts")
    /// >>> atlas.resolve(col("CD3E") > 1)
    /// col('ENSG01', layer='counts') > 1
    /// >>> atlas.resolve(col("symbol") == "CD3E")
    /// feature_column('symbol') == 'CD3E'
    /// >>> atlas.resolve(col("meta:cell_id").str.starts_with("AAA"))
    /// cell_column('cell_id').str.starts_with('AAA')
    #[pyo3(signature = (expression, /, axis = None))]
    #[gen_stub(override_return_type(type_repr = "FeatureExpr[_D]", imports = ()))]
    fn resolve(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "FeatureExpr[_D]", imports = ()))] expression: &Bound<
            '_,
            PyAny,
        >,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"features\", 1] | None", imports = ("typing",)))]
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let axis = axis_argument("resolve", axis).map_err(|error| to_py_err(py, &error))?;
        let Some(any) = AnyExpr::extract(expression) else {
            return Err(to_py_err(
                py,
                &wrong_type(
                    "resolve",
                    "a CellExpr, a FeatureExpr or a ColExpr",
                    expression,
                ),
            ));
        };
        match any
            .on_axis(&self.plan, "resolve", axis)
            .map_err(|error| to_py_err(py, &error))?
        {
            SidedExpr::Cell(expression) => {
                let resolved = self.plan.resolve(&expression);
                PyCellExpr::from_core(resolved.map_err(|error| to_py_err(py, &error))?)
                    .into_py_any(py)
            }
            SidedExpr::Feature(expression) => {
                let resolved = self.plan.resolve(&expression);
                PyFeatureExpr::from_core(resolved.map_err(|error| to_py_err(py, &error))?)
                    .into_py_any(py)
            }
        }
    }

    /// Keep the cells or the features where a boolean expression is true.
    ///
    /// A ``CellExpr`` filters cells, a ``FeatureExpr`` filters features (R5). An expression
    /// of ``col(...)`` names filters the axis its names are found on: ``col("n_counts") >
    /// 200`` the cells, ``col("highly_variable")`` the features. A name found on both axes is
    /// an error that asks for ``axis=``, never a guess. The predicate
    /// is resolved against this plan now (R6): its names are checked and stored in full.
    /// Which cells or features it keeps is known only when the plan runs. After a feature
    /// filter, a derived cell column that the store computed over all features (one whose
    /// ``schema.json`` entry records ``lineage``, such as a stored ``n_features``) is stale:
    /// reading it raises ``CP-E301``; read ``cell_column(name).recompute()`` instead.
    ///
    /// Parameters
    /// ----------
    /// predicate : CellExpr[Boolean], FeatureExpr[Boolean] or ColExpr[Boolean]
    ///     One value per cell or feature; where it is ``True`` the cell or feature is kept,
    ///     where it is ``False`` or null it is dropped. A column read (``Unknown`` until
    ///     resolved) must be stored as ``Boolean``.
    /// axis : {"cells", "features"} or None, default=None
    ///     The axis to filter: ``"cells"`` or ``0``, ``"features"`` or ``1``. ``None`` takes
    ///     it from the predicate. The axis of a ``CellExpr`` or ``FeatureExpr`` is known, so
    ///     there it can only confirm it.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``predicate`` is not an expression, or not boolean once resolved.
    /// ResolutionError
    ///     ``CP-E222``: a ``col(...)`` name means something on both axes, and ``axis`` is not
    ///     given. ``CP-E210``: a name in ``predicate`` matches nothing, and the other
    ///     errors of ``resolve``.
    /// AxisError
    ///     ``CP-E223``: ``axis`` is not the axis of ``predicate``. ``CP-E202``: one
    ///     ``col(...)`` name is found on the cells only and another on the features only.
    /// PlanError
    ///     ``CP-E215``: ``axis`` is none of the values above.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store)
    /// >>> print(atlas.filter(feature_column("feature_type") == "Gene Expression"))
    /// FILTER_FEATURES feature_column('feature_type') == 'Gene Expression'
    /// SCAN "..." (2 cells x 3 features)
    /// >>> print(atlas.filter(total_counts(layer="counts") >= 6))
    /// FILTER_CELLS total_counts(layer='counts') >= 6
    /// SCAN "..." (2 cells x 3 features)
    /// >>> print(atlas.filter(col("symbol") == "CD3E"))
    /// FILTER_FEATURES feature_column('symbol') == 'CD3E'
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (predicate, /, axis = None))]
    fn filter(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "_FeatureExprBoolean", imports = ()))]
        predicate: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"features\", 1] | None", imports = ("typing",)))]
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let axis = axis_argument("filter", axis).map_err(|error| to_py_err(py, &error))?;
        let Some(any) = AnyExpr::extract(predicate) else {
            let error = wrong_type("filter", "a boolean CellExpr or FeatureExpr", predicate);
            return Err(to_py_err(py, &error));
        };
        let plan = any
            .on_axis(&self.plan, "filter", axis)
            .and_then(|predicate| match predicate {
                SidedExpr::Cell(predicate) => self.plan.filter_cells(&predicate),
                SidedExpr::Feature(predicate) => self.plan.filter_features(&predicate),
            });
        self.derive(py, plan)
    }

    /// Keep the given features, in the given order.
    ///
    /// Parameters
    /// ----------
    /// feature_ids : list of str
    ///     Feature IDs (the store's ``feature_id`` column), or symbols with
    ///     ``by="symbol"``; each once.
    /// by : {"id", "symbol"}, default="id"
    ///     Whether ``feature_ids`` holds feature IDs or symbols. A symbol must name exactly
    ///     one feature (``CP-E204`` lists the features otherwise). It is resolved to its
    ///     feature ID when called (R6).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210``: a feature ID or symbol is not in the store, with the closest ones.
    ///     ``CP-E204``: a symbol of several features. ``CP-E214``: ``by`` is not ``"id"`` or
    ///     ``"symbol"``.
    /// RemovedFeatureError
    ///     ``CP-E203``: a feature was removed earlier in the plan.
    /// PlanError
    ///     ``CP-E215``: a feature ID or symbol is listed twice.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).select_features(["ENSG03", "ENSG01"]))
    /// SELECT_FEATURES ['ENSG03', 'ENSG01']
    /// SCAN "..." (2 cells x 3 features)
    /// >>> print(scan(store).select_features(["MS4A1", "CD3E"], by="symbol"))
    /// SELECT_FEATURES ['ENSG03', 'ENSG01']
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (feature_ids, /, *, by = "id"))]
    fn select_features(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        feature_ids: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"id\", \"symbol\"]", imports = ("typing",)))]
        by: &str,
    ) -> PyResult<Self> {
        let by_symbol = by_symbol(py, "select_features", by)?;
        let features = chain::strings(py, "select_features", "feature_ids", feature_ids)?;
        let plan = if by_symbol {
            self.plan.select_features_by_symbol(features)
        } else {
            self.plan.select_features(features)
        };
        self.derive(py, plan)
    }

    /// Keep the given cells.
    ///
    /// The cells stream in the store's order, not in the order given (deviations.md).
    /// Whether every ID names a cell is checked when the plan runs (the cell IDs are
    /// not read when the plan is built).
    ///
    /// Parameters
    /// ----------
    /// cell_ids : list of str
    ///     Cell IDs (the store's ``cell_id`` column), each once.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210``: a cell ID is empty (here), or names no cell of the plan (when
    ///     it runs).
    /// PlanError
    ///     ``CP-E215``: a cell ID is listed twice.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).take_cells(["AAAG-1"]))
    /// TAKE_CELLS ['AAAG-1']
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (cell_ids, /))]
    fn take_cells(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        cell_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let cell_ids = chain::strings(py, "take_cells", "cell_ids", cell_ids)?;
        self.derive(py, self.plan.take_cells(cell_ids))
    }

    /// Keep cells drawn at random (scanpy's ``pp.sample``).
    ///
    /// With ``by``, the number or the share is drawn from each group, so
    /// ``sample(500, by="cell_type", seed=0)`` keeps 500 cells of every cell type. The cells
    /// are drawn without replacement from those that reach the step, and stay in the store's
    /// order. The same seed gives the same cells on any number of threads.
    ///
    /// Parameters
    /// ----------
    /// n : int or None, default=None
    ///     How many cells are kept, of each group with ``by``. A group with fewer keeps all of
    ///     its cells. Give ``n`` or ``fraction``.
    /// fraction : float or None, default=None
    ///     The share of the cells that is kept, above 0 and at most 1, of each group with
    ///     ``by``; the number of cells is rounded down.
    /// by : str or None, default=None
    ///     The cell column whose values are the groups; ``None`` to draw from all cells as
    ///     one.
    /// seed : int
    ///     The seed of the draw.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: both or neither of ``n`` and ``fraction`` are given, ``n`` is less
    ///     than 1, or ``fraction`` is not above 0 and at most 1; when the plan runs, a cell
    ///     has no value (null) in ``by``.
    /// ResolutionError
    ///     ``CP-E210``: ``by`` is not a cell column of the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store)
    /// >>> print(atlas.sample(1, seed=0))
    /// SAMPLE n=1 seed=0
    /// SCAN "..." (2 cells x 3 features)
    /// >>> atlas.sample(1, seed=0).count_cells()
    /// 1
    #[pyo3(signature = (n = None, *, fraction = None, by = None, seed))]
    fn sample(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] n: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        fraction: Option<&Bound<'_, PyAny>>,
        by: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<Self> {
        const METHOD: &str = "sample";
        if let Some(share) = n.filter(|n| n.is_instance_of::<PyFloat>()) {
            let accepted = "an int of 1 or more, or fraction= for a share of the cells";
            let error = chain::refuse(METHOD, "n", share, "it is not an int", accepted)?;
            return self.derive(py, Err(error));
        }
        let n = chain::optional_integer(py, METHOD, "n", n, 1)?;
        let fraction = chain::optional_float(py, METHOD, "fraction", fraction)?;
        let seed = chain::integer(py, METHOD, "seed", seed, 0)?;
        let size = one_of(
            METHOD,
            ("n", n.map(SampleSize::Count)),
            ("fraction", fraction.map(SampleSize::Fraction)),
        );
        self.derive(py, size.and_then(|size| self.plan.sample(size, by, seed)))
    }

    /// Add or replace cell columns, each computed from a cell expression.
    ///
    /// The expressions are resolved against this plan now (R6) and computed when the
    /// plan runs. A name equal to a stored column replaces it.
    ///
    /// Parameters
    /// ----------
    /// **columns : CellExpr or ColExpr
    ///     The new columns, by name. A ``ColExpr`` is read on the cells.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: a value is not a ``CellExpr``.
    /// ResolutionError
    ///     ``CP-E210``: a name in an expression matches nothing, and the other errors
    ///     of ``resolve``.
    /// PlanError
    ///     ``CP-E215``: no column is given.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).with_cells(n_counts=total_counts(layer="counts")))
    /// WITH_CELLS "n_counts" = total_counts(layer='counts')
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (**columns))]
    fn with_cells(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "CellExpr[ExprDtype] | ColExpr[ExprDtype]", imports = ()))]
        columns: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut named = Vec::new();
        for (name, value) in columns.into_iter().flatten() {
            let Some(expression) = AnyExpr::cell(&value) else {
                let error = wrong_type("with_cells", "a CellExpr", &value);
                return Err(to_py_err(py, &error));
            };
            named.push((name.extract::<String>()?, expression));
        }
        if named.is_empty() {
            return Err(to_py_err(py, &no_columns("with_cells")));
        }
        self.derive(py, self.plan.with_cells(named))
    }

    /// Add or replace feature columns, each computed from a feature expression.
    ///
    /// The expressions are resolved against this plan now (R6) and computed when the
    /// plan runs. A name equal to a stored column replaces it.
    ///
    /// Parameters
    /// ----------
    /// **columns : FeatureExpr or ColExpr
    ///     The new columns, by name. A ``ColExpr`` is read on the features.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: a value is not a ``FeatureExpr``.
    /// ResolutionError
    ///     ``CP-E210``: a name in an expression matches nothing, and the other errors
    ///     of ``resolve``.
    /// PlanError
    ///     ``CP-E215``: no column is given.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).with_features(is_cd3e=feature_column("symbol") == "CD3E"))
    /// WITH_FEATURES "is_cd3e" = feature_column('symbol') == 'CD3E'
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (**columns))]
    fn with_features(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "FeatureExpr[ExprDtype] | ColExpr[ExprDtype]", imports = ()))]
        columns: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut named = Vec::new();
        for (name, value) in columns.into_iter().flatten() {
            let Some(expression) = AnyExpr::feature(&value) else {
                let error = wrong_type("with_features", "a FeatureExpr", &value);
                return Err(to_py_err(py, &error));
            };
            named.push((name.extract::<String>()?, expression));
        }
        if named.is_empty() {
            return Err(to_py_err(py, &no_columns("with_features")));
        }
        self.derive(py, self.plan.with_features(named))
    }

    /// Add cell columns computed outside cytoplex, matched by cell ID.
    ///
    /// Cell type labels, doublet scores or sample metadata from another tool or a CSV file.
    /// A left join: the cells and their order do not change. A cell whose ID is not in
    /// ``frame`` gets null, and an ID the plan does not have is ignored. Later steps and the
    /// sinks read the new columns like any other.
    ///
    /// Parameters
    /// ----------
    /// frame : polars.DataFrame
    ///     One row per cell ID, in any order. Every column but ``on`` is added, under its own
    ///     name. A column the cell table already has is replaced: a cell missing from
    ///     ``frame`` then gets null, not its old value. ``String`` and ``Categorical``
    ///     columns become an ``Enum`` whose categories are sorted, as a store holds text.
    /// on : str
    ///     The column of ``frame`` that holds the cell IDs, as text. Its own name is free.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. The frame is copied into the plan once, so
    ///     the plan JSON and a store's provenance hold it whole. Nothing is read from the
    ///     store.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``frame`` is not a ``polars.DataFrame`` (collect a ``LazyFrame``
    ///     first).
    /// PlanError
    ///     ``CP-E215``: ``frame`` has no column ``on``, or that column is not text, holds a
    ///     null or repeats an ID; ``frame`` has no other column, one whose name is reserved
    ///     (``cell_id``, ``feature_id``), empty or has a ``:``, or one of a dtype a store does
    ///     not hold (dates, lists, ...).
    ///     ``CP-E215``: no ID of ``frame`` is a cell of the scanned store, usually because
    ///     the IDs are written differently. Checked when the plan runs, against every cell
    ///     of the store, so a filter that leaves only cells without a label is no error.
    ///     ``CP-E216``: the plan ends in a sink.
    ///
    /// Examples
    /// --------
    /// >>> import polars as pl
    /// >>> labels = pl.DataFrame({"barcode": ["AAAG-1", "TTTT-1"], "cell_type": ["B", "T"]})
    /// >>> atlas = scan(store).join_cells(labels, on="barcode")
    /// >>> print(atlas)
    /// JOIN_CELLS "cell_type" (2 IDs)
    /// SCAN "..." (2 cells x 3 features)
    /// >>> atlas.pull("cell_type").to_list()
    /// [None, 'B']
    #[pyo3(signature = (frame, /, *, on))]
    fn join_cells(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
        frame: &Bound<'_, PyAny>,
        on: &str,
    ) -> PyResult<Self> {
        let join = join_frame::joined_frame(py, Axis::Cells, frame, on)?;
        self.derive(py, self.plan.join_table(join))
    }

    /// Add feature columns computed outside cytoplex, matched by feature ID.
    ///
    /// Feature annotations from another tool or a CSV file: biotypes, marker lists, scores.
    /// A left join: the features and their order do not change. A feature whose ID is not
    /// in
    /// ``frame`` gets null, and an ID the plan does not have is ignored. Later steps and the
    /// sinks read the new columns like any other.
    ///
    /// Parameters
    /// ----------
    /// frame : polars.DataFrame
    ///     One row per feature ID, in any order. Every column but ``on`` is added, under
    ///     its own name. A column the feature table already has is replaced: a feature
    ///     missing from
    ///     ``frame`` then gets null, not its old value. ``String`` and ``Categorical``
    ///     columns become an ``Enum`` whose categories are sorted, as a store holds text.
    /// on : str
    ///     The column of ``frame`` that holds the feature IDs, as text. Its own name is
    ///     free.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. The frame is copied into the plan once, so
    ///     the plan JSON and a store's provenance hold it whole. Nothing is read from the
    ///     store.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``frame`` is not a ``polars.DataFrame`` (collect a ``LazyFrame``
    ///     first).
    /// PlanError
    ///     ``CP-E215``: ``frame`` has no column ``on``, or that column is not text, holds a
    ///     null or repeats an ID; ``frame`` has no other column, one whose name is reserved
    ///     (``feature_id``, ``cell_id``, ``symbol``), empty or has a ``:``, or one of a dtype a store does
    ///     not hold (dates, lists, ...).
    ///     ``CP-E215``: no ID of ``frame`` is a feature of the scanned store, usually
    ///     because the IDs are written differently. Checked when the plan is built.
    ///     ``CP-E216``: the plan ends in a sink.
    ///
    /// Examples
    /// --------
    /// >>> import polars as pl
    /// >>> markers = pl.DataFrame({"feature": ["ENSG03", "ENSG01"], "lineage": ["B", "T"]})
    /// >>> atlas = scan(store).join_features(markers, on="feature")
    /// >>> print(atlas)
    /// JOIN_FEATURES "lineage" (2 IDs)
    /// SCAN "..." (2 cells x 3 features)
    /// >>> atlas.features.to_polars()["lineage"].to_list()
    /// ['T', None, 'B']
    #[pyo3(signature = (frame, /, *, on))]
    fn join_features(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
        frame: &Bound<'_, PyAny>,
        on: &str,
    ) -> PyResult<Self> {
        let join = join_frame::joined_frame(py, Axis::Features, frame, on)?;
        self.derive(py, self.plan.join_table(join))
    }

    /// Add a cell embedding computed outside cytoplex (scvi-tools, Harmony, ...).
    ///
    /// The import side of the interop hooks (task 6.11): run a tool on what a terminal
    /// exported (``to_anndata``, ``Matrix.to_dense``, ``Matrix.to_torch``,
    /// ``Embedding.to_numpy``, ``torch.from_dlpack(embedding)``) and store its output
    /// back. Row ``r`` belongs to the ``r``-th cell of this plan, in ``cell_ids()``
    /// order, the order every export uses. Later steps read it by name like any
    /// embedding: ``neighbors(embedding=...)``, ``embedding(...)``, the sinks.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of the cell embedding (a new name, or an embedding to replace; scanpy
    ///     calls scvi's ``"X_scVI"`` and Harmony's ``"X_pca_harmony"``).
    /// values : numpy.ndarray or DLPack tensor
    ///     A 2-D ``float32`` or ``float64`` array of shape ``(n_cells, n_components)``,
    ///     finite, any memory order; or any object with ``__dlpack__`` on the CPU (a
    ///     torch tensor), read through ``numpy.from_dlpack``. Other dtypes are refused
    ///     rather than converted: cast first (``values.astype(numpy.float32)``).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. The values are copied into the plan once,
    ///     in their dtype and bit for bit, so changing ``values`` afterwards changes
    ///     nothing; plans built on it share that copy. Nothing is read from the store.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``values`` is neither a NumPy array nor a DLPack tensor.
    /// PlanError
    ///     ``CP-E215``: ``values`` is not 2-D, not ``float32`` or ``float64``, has no
    ///     column, holds a NaN or an infinity, or has another row count than the
    ///     plan's cells (checked when the plan is built if the count is known, else
    ///     when it runs: after a filter on cells), is a masked array, or is not in
    ///     native byte order; or ``name`` is not a valid member name or names a feature
    ///     embedding (``pca``'s loadings).
    ///     ``CP-E216``: the plan ends in a sink.
    ///
    /// Examples
    /// --------
    /// >>> import numpy as np
    /// >>> latent = np.array([[0.5, -1.0], [2.0, 0.25]], dtype=np.float32)
    /// >>> atlas = scan(store).with_embedding("X_scVI", latent)
    /// >>> print(atlas)
    /// WITH_EMBEDDING "X_scVI" (2 cells x 2 float32)
    /// SCAN "..." (2 cells x 3 features)
    /// >>> atlas.embedding("X_scVI").to_numpy()
    /// array([[ 0.5 , -1.  ],
    ///        [ 2.  ,  0.25]], dtype=float32)
    ///
    /// A row count that does not match the plan is refused when the plan is built:
    ///
    /// >>> scan(store).with_embedding("X_scVI", np.zeros((3, 2), np.float32))
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.PlanError: CP-E215: with_embedding(..., values=3 rows) is invalid: the plan has 2 cells...
    #[pyo3(signature = (name, values, /))]
    fn with_embedding(
        &self,
        py: Python<'_>,
        name: &str,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64] | _SupportsDLPack", imports = ("numpy.typing", "numpy")))]
        values: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let plan = handoff::given_embedding(py, name, values)
            .and_then(|params| self.plan.with_embedding(params));
        self.derive(py, plan)
    }

    /// Scale every cell to the same total count (scanpy's ``normalize_total``).
    ///
    /// Each cell's values are multiplied by ``target_sum / total``, its total over the
    /// features of the plan; a cell with total 0 stays 0. Writes ``float32``.
    ///
    /// Parameters
    /// ----------
    /// target_sum : float or None, default=None
    ///     The total of every cell afterwards; ``None`` for the median of the cells'
    ///     totals (one more pass over the cells).
    /// layer : str or None, default=None
    ///     The layer read; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"normalized"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``target_sum`` is not a positive finite ``float32``.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"normalized"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    /// StoreInputError
    ///     ``CP-E102``: ``into`` is not a valid layer name.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(1e4, layer="counts", into="normalized")
    /// >>> print(atlas)
    /// NORMALIZE_TOTAL "counts" -> "normalized" target_sum=10000
    /// SCAN "..." (2 cells x 3 features)
    ///
    /// Without ``layer`` and ``into``, each step reads what the one before it wrote
    /// and names its output after itself; the plan stores the names in full:
    ///
    /// >>> print(scan(store).with_default_layer("counts").normalize_total(1e4).log1p())
    /// LOG1P "normalized" -> "log1p"
    /// NORMALIZE_TOTAL "counts" -> "normalized" target_sum=10000
    /// WITH_DEFAULT_LAYER "counts"
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (target_sum = None, *, layer = None, into = None))]
    fn normalize_total(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        target_sum: Option<&Bound<'_, PyAny>>,
        layer: Option<&str>,
        into: Option<&str>,
    ) -> PyResult<Self> {
        let target_sum = chain::optional_float(py, "normalize_total", "target_sum", target_sum)?;
        let plan = (self.plan.into_or_default(ChainStep::NormalizeTotal, into))
            .and_then(|into| self.plan.normalize_total(target_sum, layer, &into));
        self.derive(py, plan)
    }

    /// Take ``log(1 + x)`` of every value (natural log, scanpy's ``log1p``).
    ///
    /// Writes ``float32``. Absent values stay absent (``log1p(0) == 0``).
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"log1p"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"log1p"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).with_default_layer("counts").log1p())
    /// LOG1P "counts" -> "log1p"
    /// WITH_DEFAULT_LAYER "counts"
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, into = None))]
    fn log1p(&self, py: Python<'_>, layer: Option<&str>, into: Option<&str>) -> PyResult<Self> {
        let plan = (self.plan.into_or_default(ChainStep::Log1p, into))
            .and_then(|into| self.plan.log1p(layer, &into));
        self.derive(py, plan)
    }

    /// Scale every feature to mean 0 and variance 1 (scanpy's ``scale``).
    ///
    /// Centring stores every feature of every cell (``explain()`` notes it; PCA centres
    /// sparse data implicitly). Writes ``float32``.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"scaled"``.
    /// zero_center : bool, default=True
    ///     Subtract each feature's mean; ``False`` only divides by the standard deviation
    ///     (and keeps the data sparse).
    /// max_value : float or None, default=None
    ///     Clip the scaled values to ``[-max_value, max_value]`` (``[.., max_value]``
    ///     without centring); ``None`` does not clip.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``max_value`` is not positive.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"scaled"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).scale(layer="counts", into="scaled", max_value=10))
    /// SCALE "counts" -> "scaled" zero_center=true max_value=10
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, into = None, zero_center = true, max_value = None))]
    fn scale(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        into: Option<&str>,
        zero_center: bool,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        max_value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let max_value = chain::optional_float(py, "scale", "max_value", max_value)?;
        let plan = (self.plan.into_or_default(ChainStep::Scale, into))
            .and_then(|into| self.plan.scale(layer, &into, zero_center, max_value));
        self.derive(py, plan)
    }

    /// Mark the highly variable genes (scanpy's ``highly_variable_genes``).
    ///
    /// Adds scanpy's feature columns: ``highly_variable`` (``Boolean``), ``means``,
    /// ``dispersions`` and ``dispersions_norm`` (``seurat``, ``cell_ranger``) or
    /// ``means``, ``variances``, ``variances_norm`` and ``highly_variable_rank``
    /// (``seurat_v3``; ``residual_variances`` instead of ``variances_norm`` with
    /// ``pearson_residuals``), all ``Float64``, and with ``batch_key``
    /// ``highly_variable_nbatches`` (``Int64``) and ``highly_variable_intersection``.
    /// Keep the features with ``filter(feature_column("highly_variable"))``.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read (log data for ``seurat`` and ``cell_ranger``, counts for
    ///     ``seurat_v3`` and ``pearson_residuals``); ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// flavor : {"seurat", "cell_ranger", "seurat_v3", "pearson_residuals"}, default="seurat"
    ///     The method, as scanpy's. ``pearson_residuals`` (scanpy's
    ///     ``experimental.pp.highly_variable_genes``) ranks the features by the variance of
    ///     their analytic Pearson residuals; see ``normalize_pearson_residuals``.
    /// n_top_genes : int or None, default=None
    ///     Mark this many features; ``None`` uses scanpy's dispersion cutoffs (not with
    ///     ``seurat_v3`` and ``pearson_residuals``, which need it).
    /// batch_key : str or None, default=None
    ///     A cell column: features are ranked in each batch and combined as scanpy does.
    /// theta : float or None, default=None
    ///     The overdispersion of ``pearson_residuals``; ``None`` for 100. Only with it.
    /// clip : float or None, default=None
    ///     The bound of the residuals of ``pearson_residuals``; ``None`` for the square root
    ///     of the number of cells (with ``batch_key``, of the first batch, as in scanpy).
    ///     Only with it.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an unknown ``flavor``, ``n_top_genes`` below 1,
    ///     ``pearson_residuals`` without ``n_top_genes``, or ``theta`` or ``clip`` out of
    ///     range or with another flavour.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer or ``batch_key`` is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).highly_variable_genes(layer="counts", n_top_genes=2)
    /// >>> print(atlas)
    /// HIGHLY_VARIABLE_GENES "counts" flavor=seurat n_top_genes=2
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, flavor = "seurat", n_top_genes = None, batch_key = None, theta = None, clip = None))]
    #[allow(clippy::too_many_arguments)]
    fn highly_variable_genes(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"seurat\", \"cell_ranger\", \"seurat_v3\", \"pearson_residuals\"]", imports = ("typing",)))]
        flavor: &str,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_top_genes: Option<&Bound<'_, PyAny>>,
        batch_key: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] theta: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] clip: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let n_top_genes =
            chain::optional_integer(py, "highly_variable_genes", "n_top_genes", n_top_genes, 1)?;
        let theta = chain::optional_float(py, "highly_variable_genes", "theta", theta)?;
        let clip = chain::optional_float(py, "highly_variable_genes", "clip", clip)?;
        let plan = chain::hvg_flavor(flavor).and_then(|flavor| {
            let residuals = (theta.is_some() || clip.is_some())
                .then(|| {
                    let theta = theta.unwrap_or(PearsonResiduals::DEFAULT_THETA);
                    PearsonResiduals::new("highly_variable_genes", theta, clip)
                })
                .transpose()?;
            self.plan
                .highly_variable_genes_of(layer, flavor, n_top_genes, batch_key, residuals)
        });
        self.derive(py, plan)
    }

    /// Alias of ``Atlas.highly_variable_genes``: mark the highly variable genes.
    ///
    /// A short name for the most-typed step. It calls ``highly_variable_genes`` with the
    /// same arguments and builds the same plan, which ``explain()``, plan JSON and error
    /// messages show by the full name.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     As in ``highly_variable_genes``.
    /// flavor : {"seurat", "cell_ranger", "seurat_v3", "pearson_residuals"}, default="seurat"
    ///     As in ``highly_variable_genes``.
    /// n_top_genes : int or None, default=None
    ///     As in ``highly_variable_genes``.
    /// batch_key : str or None, default=None
    ///     As in ``highly_variable_genes``.
    /// theta : float or None, default=None
    ///     As in ``highly_variable_genes``.
    /// clip : float or None, default=None
    ///     As in ``highly_variable_genes``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError, ResolutionError, MissingMemberError
    ///     As ``highly_variable_genes`` raises them.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).hvg(layer="counts", n_top_genes=2)
    /// >>> print(atlas)
    /// HIGHLY_VARIABLE_GENES "counts" flavor=seurat n_top_genes=2
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, flavor = "seurat", n_top_genes = None, batch_key = None, theta = None, clip = None))]
    #[allow(clippy::too_many_arguments)]
    fn hvg(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"seurat\", \"cell_ranger\", \"seurat_v3\", \"pearson_residuals\"]", imports = ("typing",)))]
        flavor: &str,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_top_genes: Option<&Bound<'_, PyAny>>,
        batch_key: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] theta: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] clip: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        self.highly_variable_genes(py, layer, flavor, n_top_genes, batch_key, theta, clip)
    }

    /// Replace counts by their analytic Pearson residuals (scanpy's
    /// ``experimental.pp.normalize_pearson_residuals``).
    ///
    /// The residual of a count is ``(count - mu) / sqrt(mu + mu**2 / theta)``, clipped, with
    /// ``mu`` its cell's total times its feature's total over all counts: how far the count is
    /// from what a negative binomial model without biology expects (Lause et al. 2021). It
    /// takes the place of ``normalize_total`` and ``log1p`` before ``pca``. The totals are
    /// over the features that reach the step, so select the features first, as scanpy's
    /// ``recipe_pearson_residuals`` does.
    ///
    /// Every cell gets a residual for every feature with counts, so the layer is dense
    /// (``explain()`` notes it, ``estimate()`` gives its size). Writes ``float32``.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read, raw counts; ``None`` for the layer the latest
    ///     ``normalize_total``, ``log1p`` or ``scale`` of the plan wrote, else the default
    ///     layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"pearson_residuals"``.
    /// theta : float, default=100.0
    ///     The overdispersion of every feature; ``inf`` for a Poisson model.
    /// clip : float or None, default=None
    ///     Clip the residuals to ``[-clip, clip]``; ``None`` for the square root of the
    ///     number of cells.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``theta`` is not positive or ``clip`` is negative; when the plan
    ///     runs, the layer holds values that are not counts.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"pearson_residuals"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).normalize_pearson_residuals(layer="counts"))
    /// NORMALIZE_PEARSON_RESIDUALS "counts" -> "pearson_residuals" theta=100
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, into = None, theta = None, clip = None))]
    fn normalize_pearson_residuals(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] theta: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] clip: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        let method = "normalize_pearson_residuals";
        let theta = chain::optional_float(py, method, "theta", theta)?
            .unwrap_or(PearsonResiduals::DEFAULT_THETA);
        let clip = chain::optional_float(py, method, "clip", clip)?;
        let plan = (self.plan).into_or_default(ChainStep::NormalizePearsonResiduals, into);
        let plan = plan.and_then(|into| {
            self.plan
                .normalize_pearson_residuals(layer, &into, theta, clip)
        });
        self.derive(py, plan)
    }

    /// Remove what cell columns explain of each feature (scanpy's ``pp.regress_out``).
    ///
    /// Each feature is fitted by least squares on the columns and an intercept, over the
    /// cells that reach the step, and replaced by its residuals. One column of categories,
    /// such as a batch, removes each category's mean instead, which is the same fit.
    ///
    /// Do not use it by default. It removes every difference that goes with the columns, and
    /// biology often does: cell types differ in their total counts and their mitochondrial
    /// share, and a batch or a cell cycle phase can hold a cell type of its own. The total
    /// counts are ``normalize_total``'s work already. For batches prefer
    /// ``harmony_integrate``, which corrects the embedding, and for differential expression
    /// test the values before this step, with the column in the design (``aggregate``, then
    /// ``deseq2``). It helps where a known technical effect still drives the
    /// first components and the groups of interest do not differ in it.
    ///
    /// Every cell gets a residual for every feature, so the layer is dense (``explain()``
    /// notes it, ``estimate()`` gives its size): select the features first, such as with
    /// ``filter(feature_column("highly_variable"))``. The residuals are centred at 0 and can
    /// be negative, so no step that needs counts or ``log1p`` values can read them. Writes
    /// ``float32``.
    ///
    /// Parameters
    /// ----------
    /// keys : str or sequence of str
    ///     Numeric or boolean cell columns, fitted together, or one column of categories.
    ///     A column of integers is a number, also when it holds labels. A column that the
    ///     others explain already changes nothing.
    /// layer : str or None, default=None
    ///     The layer read, normally the ``log1p`` one; ``None`` for the layer the latest
    ///     ``normalize_total``, ``log1p`` or ``scale`` of the plan wrote, else the default
    ///     layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"regressed"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: no key, a column of categories beside other keys, or a column of
    ///     cell IDs; when the plan runs, a cell has no value (null, ``NaN`` or infinite) in
    ///     a column.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"regressed"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E210``: a cell column is not in the plan.
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_cells(depth=total_counts(layer="counts"))
    /// >>> print(atlas.regress_out("depth", layer="counts"))
    /// REGRESS_OUT "counts" -> "regressed" keys=["depth"]
    /// WITH_CELLS "depth" = total_counts(layer='counts')
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (keys, *, layer = None, into = None))]
    fn regress_out(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.str | collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        keys: &Bound<'_, PyAny>,
        layer: Option<&str>,
        into: Option<&str>,
    ) -> PyResult<Self> {
        let keys = match keys.extract::<String>() {
            Ok(key) => vec![key],
            Err(_) => chain::strings(py, "regress_out", "keys", keys)?,
        };
        let plan = (self.plan).into_or_default(ChainStep::RegressOut, into);
        let plan = plan.and_then(|into| self.plan.regress_out(&keys, layer, &into));
        self.derive(py, plan)
    }

    /// Draw counts at random until a cell or the matrix has a given number of them (scanpy's
    /// ``pp.downsample_counts``).
    ///
    /// Every count is as likely to be kept as any other, without replacement. With
    /// ``counts_per_cell``, a cell with more counts is drawn down to that number and a cell
    /// with fewer keeps its own; it is computed block by block. With ``total_counts``, the
    /// counts of the whole matrix are drawn down to that number, which takes one more pass,
    /// for the total of each cell. The same seed gives the same counts on any number of
    /// threads. Features left without counts in a cell are not stored.
    ///
    /// Parameters
    /// ----------
    /// counts_per_cell : int or None, default=None
    ///     The most counts a cell keeps. Give this or ``total_counts``.
    /// total_counts : int or None, default=None
    ///     The most counts the whole matrix keeps, over the cells and features that reach the
    ///     step.
    /// seed : int
    ///     The seed of the draw.
    /// layer : str or None, default=None
    ///     The layer read, raw counts; ``None`` for the layer the latest step of the plan
    ///     wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written, ``uint32`` (a new name, or an existing layer to replace);
    ///     ``None`` for ``"downsampled"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: both or neither of ``counts_per_cell`` and ``total_counts`` are
    ///     given, or it is less than 1; when the plan runs, the layer holds values that are
    ///     not counts.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"downsampled"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).downsample_counts(1000, seed=0, layer="counts"))
    /// DOWNSAMPLE_COUNTS "counts" -> "downsampled" counts_per_cell=1000 seed=0
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (counts_per_cell = None, *, total_counts = None, seed, layer = None, into = None))]
    fn downsample_counts(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        counts_per_cell: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        total_counts: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        layer: Option<&str>,
        into: Option<&str>,
    ) -> PyResult<Self> {
        const METHOD: &str = "downsample_counts";
        let per_cell = chain::optional_integer(py, METHOD, "counts_per_cell", counts_per_cell, 1)?;
        let total = chain::optional_integer(py, METHOD, "total_counts", total_counts, 1)?;
        let seed = chain::integer(py, METHOD, "seed", seed, 0)?;
        let target = one_of(
            METHOD,
            ("counts_per_cell", per_cell.map(CountTarget::PerCell)),
            ("total_counts", total.map(CountTarget::Total)),
        );
        let plan = target.and_then(|target| {
            let into = (self.plan).into_or_default(ChainStep::DownsampleCounts, into)?;
            self.plan.downsample_counts(layer, &into, target, seed)
        });
        self.derive(py, plan)
    }

    /// Weigh the counts of an accessibility matrix by TF-IDF (muon's ``atac.pp.tfidf``).
    ///
    /// A count becomes ``log1p(tf * scale_factor) * log1p(idf)``, with ``tf`` its share of
    /// its cell's counts and ``idf`` the number of cells divided by its feature's total: it
    /// evens out the depth of the cells and weighs a peak seen in few cells more. It takes
    /// the place of ``normalize_total`` and ``log1p`` for peaks and tiles, before ``lsi``.
    /// The totals are over the cells and features that reach the step. Zeros stay zeros, so
    /// the layer is as sparse as the one read. Computed in ``float64``, written as
    /// ``float32``.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read, counts of fragments or reads (or 0 and 1); ``None`` for the
    ///     layer the latest step of the plan wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"tfidf"``.
    /// scale_factor : float, default=10000.0
    ///     What ``tf`` is multiplied by.
    /// log_tf : bool, default=True
    ///     Take ``log1p`` of the scaled ``tf``.
    /// log_idf : bool, default=True
    ///     Take ``log1p`` of ``idf``.
    /// log_tfidf : bool, default=False
    ///     Take ``log1p`` of the product instead; needs ``log_tf=False`` and
    ///     ``log_idf=False``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``scale_factor`` is not positive, or ``log_tfidf`` is used with
    ///     ``log_tf`` or ``log_idf``; when the plan runs, the layer holds a negative value,
    ///     NaN or infinity.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"tfidf"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).tfidf(layer="counts"))
    /// TFIDF "counts" -> "tfidf" scale_factor=10000 log_tf=true log_idf=true log_tfidf=false
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, into = None, scale_factor = None, log_tf = true, log_idf = true, log_tfidf = false))]
    #[allow(clippy::too_many_arguments)] // muon's parameters
    fn tfidf(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        scale_factor: Option<&Bound<'_, PyAny>>,
        log_tf: bool,
        log_idf: bool,
        log_tfidf: bool,
    ) -> PyResult<Self> {
        let scale_factor = chain::optional_float(py, "tfidf", "scale_factor", scale_factor)?;
        let weights = Tfidf {
            scale_factor: scale_factor.unwrap_or(Tfidf::default().scale_factor),
            log_tf,
            log_idf,
            log_tfidf,
        };
        let plan = (self.plan.into_or_default(ChainStep::Tfidf, into))
            .and_then(|into| self.plan.tfidf(layer, &into, weights));
        self.derive(py, plan)
    }

    /// Normalize protein counts by their centred log-ratio (Seurat's ``CLR`` and muon's
    /// ``prot.pp.clr``).
    ///
    /// A count ``x`` becomes ``log1p(x / g)``, with ``g = exp(mean(log1p(x)))`` a geometric
    /// mean that zeros count in. It takes the place of ``normalize_total`` and ``log1p`` for
    /// the proteins of CITE-seq: a protein panel is small, so a few abundant proteins would
    /// decide a cell's total, and they weigh less in a geometric mean.
    ///
    /// With ``per="cell"``, ``g`` is that of a cell over its proteins, which evens out how
    /// many counts the cells have; it is computed block by block. With ``per="feature"``, ``g``
    /// is that of a protein over the cells, which evens out how strongly the antibodies stain
    /// but leaves the depth of the cells in, and takes one more pass. Seurat's and muon's own
    /// default is ``per="feature"`` (``margin = 1``, ``axis=0``).
    ///
    /// The means are over the cells and features that reach the step, so give it the proteins
    /// alone: a modality, or a filter on ``feature_type``. Zeros stay zeros, so the layer is as
    /// sparse as the one read, and no value is negative. Computed in ``float64``, written as
    /// ``float32``.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read, raw counts; ``None`` for the layer the latest step of the plan
    ///     wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"clr"``.
    /// per : {"cell", "feature"}, default="cell"
    ///     What each geometric mean is of: a cell over its features, or a feature over the
    ///     cells.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``per`` is neither of the two; when the plan runs, the layer holds a
    ///     negative value, NaN or infinity.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"clr"``; pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).normalize_clr(layer="counts"))
    /// NORMALIZE_CLR "counts" -> "clr" per=cell
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, into = None, per = "cell"))]
    fn normalize_clr(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"cell\", \"feature\"]", imports = ("typing",)))]
        per: &str,
    ) -> PyResult<Self> {
        let plan = chain::clr_per(per).and_then(|per| {
            let into = (self.plan).into_or_default(ChainStep::NormalizeClr, into)?;
            self.plan.normalize_clr(layer, &into, per)
        });
        self.derive(py, plan)
    }

    /// Normalize protein counts by the background of the empty droplets (the R package
    /// ``dsb``'s ``DSBNormalizeProtein`` and muon's ``prot.pp.dsb``).
    ///
    /// Antibodies that float free in the sample give every droplet some counts. First, a
    /// count ``x`` becomes ``(log(x + 10) - mean) / std``, with the mean and standard deviation
    /// of its protein in ``background``: how far above the ambient level it is, 0 being that
    /// level. Then, with ``denoise``, what the technical noise of each cell explains is taken
    /// off. A cell's own background is the lower mean of two normal distributions fitted to its
    /// values. With ``isotype_controls``, the noise is the first principal component of that
    /// background and the controls; without them it is the background alone. A line is fitted
    /// for each protein on the noise, and its slope times the noise is subtracted.
    ///
    /// Give it the proteins alone, isotype controls included: a modality, or a filter on
    /// ``feature_type``. The layer is dense, and its values may be negative. Use it as it is
    /// for ``pca``, plots and thresholds: ``normalize_total``, ``log1p`` and ``normalize_clr`` are
    /// for counts. Computed in ``float64``, written as ``float32``.
    ///
    /// Parameters
    /// ----------
    /// background : polars.DataFrame
    ///     What ``dsb_background`` gives for the raw matrix of the same sample:
    ///     ``feature_id``, ``mean`` and ``std``, with every feature of this plan. Other columns
    ///     and features are ignored.
    /// isotype_controls : list of str or None, default=None
    ///     The feature IDs of the isotype controls, antibodies that bind nothing in the
    ///     sample. They improve the estimate of the noise; ``None`` does without.
    /// denoise : bool, default=True
    ///     Whether to take the noise of each cell off. ``False`` stops after the first step,
    ///     which needs no pass over the cells.
    /// layer : str or None, default=None
    ///     The layer read, raw counts; ``None`` for the layer the latest step of the plan
    ///     wrote, else the default layer.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace);
    ///     ``None`` for ``"dsb"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read, only ``background`` is copied.
    ///
    /// Warns
    /// -----
    /// UserWarning
    ///     When the plan runs: a protein has a ``std`` below 0.05, which makes its values very
    ///     large.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``background`` lacks a feature of the plan, has one twice, or has no
    ///     variation for one (``std`` 0); an isotype control is listed twice, or given with
    ///     ``denoise=False``; fewer than 3 features to denoise with. After a filter on data the
    ///     features are checked when the plan runs. When the plan runs: the
    ///     layer holds a negative value, NaN or infinity, or an isotype control has the same
    ///     count in every cell.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer ``"dsb"``;
    ///     pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E210``: an isotype control is no feature of the plan. ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the
    ///     plan has no default layer.
    /// RemovedFeatureError
    ///     ``CP-E203``: an earlier step removed an isotype control.
    /// ExpressionError
    ///     ``CP-E205``: ``background`` is not a ``polars.DataFrame``.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> import polars as pl
    /// >>> proteins = ["ENSG01", "ENSG02", "ENSG03"]
    /// >>> background = pl.DataFrame({"feature_id": proteins}).with_columns(mean=2.5, std=0.2)
    /// >>> print(scan(store).normalize_dsb(background, denoise=False, layer="counts"))
    /// NORMALIZE_DSB "counts" -> "dsb" background=3 features denoise=false
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (background, /, *, isotype_controls = None, denoise = true, layer = None, into = None))]
    fn normalize_dsb(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
        background: &Bound<'_, PyAny>,
        isotype_controls: Option<Vec<String>>,
        denoise: bool,
        layer: Option<&str>,
        into: Option<&str>,
    ) -> PyResult<Self> {
        let (feature_ids, means, stds) = dsb::columns(py, background)?;
        let plan = (self.plan)
            .into_or_default(ChainStep::NormalizeDsb, into)
            .and_then(|into| {
                let params = Dsb {
                    feature_ids: feature_ids.into(),
                    means: means.into(),
                    stds: stds.into(),
                    denoise,
                    isotype_controls: isotype_controls.unwrap_or_default().into(),
                };
                self.plan.normalize_dsb(layer, &into, params)
            });
        self.derive(py, plan)
    }

    /// Latent semantic indexing: the truncated SVD of a layer, without centring (muon's
    /// ``atac.tl.lsi``), usually of a ``tfidf`` layer.
    ///
    /// Adds the cell embedding ``into`` (one row per cell) and the feature embedding
    /// ``into + "_loadings"`` (the right singular vectors), which ``neighbors`` then uses by
    /// default. ``embedding(...).variance_ratio()`` gives each component's squared singular
    /// value over ``n_cells - 1`` (the square of muon's ``stdev``) as ``variance``, and its
    /// share of the total as ``variance_ratio``.
    ///
    /// The first component mostly follows how many counts a cell has, not what cell it is.
    /// Look at it, and leave it out with ``drop_first=True`` if it does.
    ///
    /// Computed as ``pca`` is: it passes over the layer until every component has settled,
    /// holds its input in memory unless a ``memory_limit`` leaves no room for it, and never
    /// densifies it. Every feature is used, also after ``highly_variable_genes``. Each
    /// component's largest absolute loading is positive.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read; ``None`` for the layer the latest step of the plan wrote (such
    ///     as ``tfidf``), else the default layer.
    /// into : str or None, default=None
    ///     Name of the cell embedding written; ``None`` for ``"X_lsi"``.
    /// n_components : int or None, default=None
    ///     Components computed; ``None`` for 50, or one less than the cells or features that
    ///     reach the step, whichever is fewer, if that is 50 or less.
    /// seed : int
    ///     Seed of the random start (the same seed gives the same result).
    /// scale_embeddings : bool, default=True
    ///     Scale each component to mean 0 and standard deviation 1 over the cells, so that
    ///     all of them count the same in ``neighbors``; ``False`` for the left singular
    ///     vectors, each of length 1.
    /// drop_first : bool, default=False
    ///     Leave the first component out of both embeddings, which are then one component
    ///     narrower than ``n_components``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``n_components`` is below 1 (below 2 with ``drop_first``) or above
    ///     the cells or features (checked again when the plan runs), or ``seed`` is negative.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the embedding
    ///     ``"X_lsi"`` (or ``"X_lsi_loadings"``); pass ``into=`` to name the output.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).tfidf(layer="counts").lsi(n_components=2, seed=0)
    /// >>> print(atlas)
    /// LSI "tfidf" -> "X_lsi" n_components=2 seed=0 scale_embeddings=true drop_first=false
    /// TFIDF "counts" -> "tfidf" scale_factor=10000 log_tf=true log_idf=true log_tfidf=false
    /// SCAN "..." (2 cells x 3 features)
    /// >>> atlas.embedding("X_lsi").to_numpy().shape
    /// (2, 2)
    #[pyo3(signature = (*, layer = None, into = None, n_components = None, seed, scale_embeddings = true, drop_first = false))]
    #[allow(clippy::too_many_arguments)] // muon's parameters, the seed and drop_first
    fn lsi(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        scale_embeddings: bool,
        drop_first: bool,
    ) -> PyResult<Self> {
        let n_components = chain::optional_integer(py, "lsi", "n_components", n_components, 1)?;
        let seed = chain::integer(py, "lsi", "seed", seed, 0)?;
        let output = Lsi {
            scale_embeddings,
            drop_first,
        };
        let plan = (self.plan.into_or_default(ChainStep::Lsi, into))
            .and_then(|into| self.plan.lsi(layer, &into, n_components, seed, output));
        self.derive(py, plan)
    }

    /// Principal components of a layer (scanpy's ``pca``, implicit centring).
    ///
    /// Adds the cell embedding ``into`` (one row per cell, ``n_components`` wide) and the
    /// feature embedding ``into + "_loadings"``.
    ///
    /// It passes over the layer until the components have settled (a randomized block
    /// Krylov method, which never densifies it): until every component's residual
    /// ``|C v - variance v|`` (``C`` the features' covariance, ``v`` the loadings) is at
    /// most 1e-4 of its variance. The closer together the variances are, as in scaled data,
    /// the more passes that takes; ``explain()`` shows the most it makes, ``passes<=32``.
    /// If the components have not settled by then, the run gives them as they are, with a
    /// ``UserWarning``.
    /// It holds its input in memory (sparse, as stored) and reads it from the store
    /// once for all of its passes, unless a ``memory_limit`` leaves no room for it; the
    /// result is the same either way (``explain()`` says ``input held``, task 5.12).
    ///
    /// With ``features`` (scanpy's ``mask_var``) the components are computed over the
    /// features where the predicate is true, with the same result as ``filter(features)``
    /// before the PCA, but the plan keeps every feature: later steps (marker ranking,
    /// plots) still see all of them, and a feature outside the set has loadings of 0. As in
    /// scanpy, after
    /// ``highly_variable_genes`` that is the highly variable genes unless
    /// ``features=None``.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer read; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// into : str or None, default=None
    ///     Name of the cell embedding written; ``None`` for ``"X_pca"``.
    /// n_components : int or None, default=None
    ///     Components computed. ``None`` for 50, or one less than the cells or features
    ///     that reach the step (those of ``features``), whichever is fewer, if that is 50
    ///     or less (scanpy's default). That number is known only when the plan runs:
    ///     ``explain()`` says ``n_components=auto``, and until then ``schema()`` and
    ///     ``embedding(...).names()`` give the most it can be.
    /// seed : int
    ///     Seed of the random start (R7, R11: the same seed gives the same result).
    /// features : FeatureExpr[Boolean] or "auto" or None, default="auto"
    ///     The features the components are computed over: a predicate on feature columns,
    ///     such as ``feature_column("highly_variable")`` (false and null leave a feature
    ///     out);
    ///     ``None`` for every feature. ``"auto"`` is scanpy's default ``mask_var``:
    ///     ``feature_column("highly_variable")`` when the plan has that feature column at
    ///     this step (after ``highly_variable_genes``, or stored), else every feature. It
    ///     is resolved now: ``explain()`` and ``to_json()`` show the features as if typed,
    ///     and a saved plan replays them whatever the feature columns are then.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``n_components`` is below 1 or above the cells or features (those
    ///     of
    ///     ``features``, checked when the plan runs), or ``seed`` is negative.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the embedding
    ///     ``"X_pca"`` (or ``"X_pca_loadings"``); pass ``into=`` to name the output.
    /// ExpressionError
    ///     ``CP-E205``: ``features`` is not ``"auto"``, a ``FeatureExpr`` or ``None``, is
    ///     not boolean, or reads more than feature columns (store it with ``with_features``
    ///     first); with ``"auto"``, a ``highly_variable`` column that is not boolean.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(scan(store).pca(layer="counts", into="pca", n_components=1, seed=0))
    /// PCA "counts" -> "pca" n_components=1 seed=0
    /// SCAN "..." (2 cells x 3 features)
    /// >>> features = feature_column("symbol") != "CD3E"
    /// >>> print(scan(store).pca(layer="counts", into="pca", n_components=1, seed=0, features=features))
    /// PCA "counts" -> "pca" n_components=1 seed=0 features=feature_column('symbol') != 'CD3E'
    /// SCAN "..." (2 cells x 3 features)
    /// >>> print(scan(store).with_default_layer("counts").pca(n_components=1, seed=0))
    /// PCA "counts" -> "X_pca" n_components=1 seed=0
    /// WITH_DEFAULT_LAYER "counts"
    /// SCAN "..." (2 cells x 3 features)
    /// >>> hvg = scan(store).highly_variable_genes(layer="counts", n_top_genes=2)
    /// >>> print(hvg.pca(layer="counts", n_components=1, seed=0))
    /// PCA "counts" -> "X_pca" n_components=1 seed=0 features=feature_column('highly_variable')
    /// HIGHLY_VARIABLE_GENES "counts" flavor=seurat n_top_genes=2
    /// SCAN "..." (2 cells x 3 features)
    /// >>> print(hvg.pca(layer="counts", n_components=1, seed=0, features=None))
    /// PCA "counts" -> "X_pca" n_components=1 seed=0
    /// HIGHLY_VARIABLE_GENES "counts" flavor=seurat n_top_genes=2
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (*, layer = None, into = None, n_components = None, seed, features = PcaFeatures::Auto))]
    fn pca(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        features: PcaFeatures,
    ) -> PyResult<Self> {
        let n_components = chain::optional_integer(py, "pca", "n_components", n_components, 1)?;
        let seed = chain::integer(py, "pca", "seed", seed, 0)?;
        let features = features.resolve(&self.plan);
        let plan = (self.plan.into_or_default(ChainStep::Pca, into)).and_then(|into| {
            self.plan
                .pca(layer, &into, n_components, seed, features.as_ref())
        });
        self.derive(py, plan)
    }

    /// The k nearest neighbours of every cell in a cell embedding (scanpy's
    /// ``neighbors``).
    ///
    /// Adds the cell graph of distances, ``"distances"`` (or ``into + "_distances"``),
    /// and declares the connectivities graph, ``"connectivities"`` (or
    /// ``into + "_connectivities"``).
    ///
    /// Parameters
    /// ----------
    /// embedding : str or None, default=None
    ///     The cell embedding searched, such as the ``into`` of ``pca``; ``None`` for
    ///     the one the latest ``pca`` or ``lsi`` of the plan wrote, else ``"X_pca"`` (scanpy's
    ///     ``use_rep``).
    /// n_neighbors : int, default=15
    ///     Neighbours per cell, the cell itself included (scanpy's meaning).
    /// n_components : int or None, default=None
    ///     Use the first this many columns of the embedding; ``None`` uses all.
    /// metric : {"euclidean", "cosine"}, default="euclidean"
    ///     The distance.
    /// search : {"exact", "approximate"}, default="exact"
    ///     Exact blocked search, or approximate search by cluster blocks: the cells
    ///     are clustered into about the square root of their number, and each
    ///     cluster's cells are searched only among the cells of the 40 clusters
    ///     nearest to any of them, with exact distances (task 12.11). It pays off from
    ///     a few hundred thousand cells: on an Apple M4 with 50 components and 10
    ///     threads, exact search took 0.3 s at 50,000 cells and 84 s at 1,000,000;
    ///     approximate search took about the same at 50,000 and about 16 s at
    ///     1,000,000, with a mean recall of the exact neighbours of 0.9999 or more on
    ///     the data measured.
    /// seed : int, default=0
    ///     Seed of the approximate search's clustering (R7, R11).
    /// into : str or None, default=None
    ///     Prefix of the graph names; ``None`` for scanpy's names.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``n_neighbors`` below 2 or above the cells, ``n_components``
    ///     out of range, a negative ``seed``, an unknown ``metric`` or ``search``, or
    ///     no ``embedding`` when no ``pca`` or ``lsi`` of the plan wrote one and it has no
    ///     ``"X_pca"``.
    /// MissingMemberError
    ///     ``CP-E109``: ``embedding`` is not a cell embedding of the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> print(atlas.neighbors(n_neighbors=2))
    /// NEIGHBORS "pca" -> "distances", "connectivities" n_neighbors=2 metric=Euclidean search=Exact seed=0
    /// PCA "counts" -> "pca" n_components=1 seed=0
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (
        embedding = None,
        /,
        *,
        n_neighbors = None,
        n_components = None,
        metric = "euclidean",
        search = "exact",
        seed = None,
        into = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn neighbors(
        &self,
        py: Python<'_>,
        embedding: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_neighbors: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"euclidean\", \"cosine\"]", imports = ("typing",)))]
        metric: &str,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"exact\", \"approximate\"]", imports = ("typing",)))]
        search: &str,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] seed: Option<
            &Bound<'_, PyAny>,
        >,
        into: Option<&str>,
    ) -> PyResult<Self> {
        let n_neighbors =
            chain::optional_integer(py, "neighbors", "n_neighbors", n_neighbors, 0)?.unwrap_or(15);
        let n_components =
            chain::optional_integer(py, "neighbors", "n_components", n_components, 1)?;
        let seed = chain::optional_integer(py, "neighbors", "seed", seed, 0)?.unwrap_or(0);
        let parameters = (|| {
            Ok::<_, CytoplexError>(Neighbors {
                embedding: self.plan.embedding_or_default("neighbors", embedding)?,
                n_components,
                n_neighbors,
                metric: chain::metric("neighbors", metric)?,
                search: chain::search("neighbors", search)?,
                seed,
                key: into.map(str::to_owned),
            })
        })();
        self.derive(
            py,
            parameters.and_then(|parameters| self.plan.neighbors(parameters)),
        )
    }

    /// One neighbour graph from two modalities, weighted per cell by how well each modality
    /// describes it (Seurat's ``FindMultiModalNeighbors``; muon's ``mu.pp.neighbors``).
    ///
    /// Adds three cell graphs: ``"distances"``; ``"connectivities"``, which ``umap`` and
    /// ``leiden`` read by default; and ``"shared_neighbors"``, the share of neighbours two
    /// cells have in common, which Seurat clusters (its ``wsnn``). Adds a ``float32`` cell
    /// column per modality, such as ``"rna_weight"``; the two add up to 1. Graphs and
    /// columns of the same names are replaced. The method is Hao et al. (2021), "Integrated
    /// analysis of multimodal single-cell data".
    ///
    /// Parameters
    /// ----------
    /// embeddings : Mapping of str to str
    ///     The two modalities: a name for each, which its weight column takes, and its cell
    ///     embedding in this plan, such as ``{"rna": "rna_pca", "protein": "protein_pca"}``.
    ///     To bring in the embedding of a modality saved in a store, use ``with_embedding``.
    ///     All its components are used, with every cell's row scaled to length 1.
    /// n_neighbors : int, default=20
    ///     Neighbours per cell in the graph, the cell itself not counted (Seurat's
    ///     ``k.nn``). In the search within one modality, which the weights are computed
    ///     from, the cell itself is one of them, as in Seurat.
    /// n_candidates : int, default=200
    ///     The cells nearest in each modality, the cell itself included, among which the
    ///     neighbours are chosen (Seurat's ``knn.range``). With fewer cells, all are
    ///     candidates.
    /// into : str or None, default=None
    ///     Prefix of the names of the graphs and the columns: ``into="wnn"`` gives
    ///     ``"wnn_connectivities"`` and ``"wnn_rna_weight"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: not two modalities, each with an embedding of its own of at least 2
    ///     components; ``n_neighbors`` below 2; or ``n_candidates`` not above it. When the
    ///     plan runs: no more cells than ``n_neighbors``, a value that is not finite, or
    ///     so many copies of a cell or rows of zeros that ``shared_neighbors`` would hold
    ///     more than 16 edges for each neighbour of a cell (and more than 4 million).
    /// MissingMemberError
    ///     ``CP-E109``: an embedding is not a cell embedding of the plan.
    ///
    /// Examples
    /// --------
    /// >>> import numpy as np
    /// >>> atlas = (
    /// ...     scan(store)
    /// ...     .with_embedding("rna_pca", np.eye(2))
    /// ...     .with_embedding("protein_pca", np.eye(2))
    /// ... )
    /// >>> joint = atlas.weighted_neighbors({"rna": "rna_pca", "protein": "protein_pca"})
    /// >>> joint.graphs
    /// ['distances', 'connectivities', 'shared_neighbors']
    #[pyo3(signature = (embeddings, /, *, n_neighbors = None, n_candidates = None, into = None))]
    fn weighted_neighbors(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Mapping[builtins.str, builtins.str]", imports = ("builtins", "collections.abc")))]
        embeddings: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_neighbors: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_candidates: Option<&Bound<'_, PyAny>>,
        into: Option<&str>,
    ) -> PyResult<Self> {
        const METHOD: &str = "weighted_neighbors";
        let modalities = chain::string_pairs(py, METHOD, "embeddings", embeddings)?;
        let mut parameters = WeightedNeighbors::new(("", ""), ("", ""));
        parameters.modalities = (modalities.into_iter())
            .map(|(name, embedding)| ModalityEmbedding { name, embedding })
            .collect();
        if let Some(given) = chain::optional_integer(py, METHOD, "n_neighbors", n_neighbors, 0)? {
            parameters.n_neighbors = given;
        }
        if let Some(given) = chain::optional_integer(py, METHOD, "n_candidates", n_candidates, 0)? {
            parameters.n_candidates = given;
        }
        parameters.key = into.map(str::to_owned);
        self.derive(py, self.plan.weighted_neighbors(parameters))
    }

    /// Cluster the cells of a cell graph with Leiden (scanpy's ``leiden``).
    ///
    /// Adds the cell column ``into``: one cluster label per cell.
    ///
    /// Parameters
    /// ----------
    /// graph : str, default="connectivities"
    ///     The cell graph clustered, such as the connectivities ``neighbors`` declares.
    /// resolution : float, default=1.0
    ///     Higher values give more, smaller clusters.
    /// n_iterations : int, default=3
    ///     The most times the clustering is improved from start to end; ``-1`` repeats until
    ///     no cell moves (scanpy's default), which takes many times longer on large data for
    ///     slightly better clusters.
    /// seed : int
    ///     Seed of the random steps (R7, R11: the same seed gives the same clusters).
    /// into : str or None, default=None
    ///     The cell column written; ``None`` for ``"leiden"``, or ``"leiden_R"`` with
    ///     ``restrict_to``.
    /// restrict_to : tuple of (str, list of str) or None, default=None
    ///     Cluster only some cells again: a cell column of labels and the labels whose cells
    ///     are clustered, together, on the part of the graph between them. Their new label is
    ///     the old one, a comma and a number (``"3,0"``, ``"3,1"``; of several labels
    ///     ``"3-4,0"``), number 0 the largest cluster. The other cells keep their label (a
    ///     missing one stays missing). ``None`` clusters every cell.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``resolution`` is not positive, ``n_iterations`` is not an int of 1 or
    ///     more or -1, ``seed`` is not an int of 0 or more,
    ///     ``into`` is not a valid column name, or ``restrict_to`` is not a column of
    ///     labels with a list of different labels; when collected, no cell has
    ///     a label, or a new label is already the label of another cell.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the cell column
    ///     ``"leiden"`` (``"leiden_R"`` with ``restrict_to``); pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``graph`` is not a cell graph of the plan.
    /// ResolutionError
    ///     ``CP-E210``: the column of ``restrict_to`` is not a cell column of the plan.
    ///     ``CP-E214`` (when collected): no cell has one of its labels.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> atlas = atlas.neighbors(n_neighbors=2).leiden(seed=0)
    /// >>> print(str(atlas).splitlines()[0])
    /// LEIDEN "connectivities" -> "leiden" resolution=1 seed=0 n_iterations=3
    /// >>> atlas = atlas.leiden(restrict_to=("leiden", ["0"]), seed=0)
    /// >>> print(str(atlas).splitlines()[0])
    /// LEIDEN "connectivities" -> "leiden_R" resolution=1 seed=0 n_iterations=3 restrict_to="leiden" in ["0"]
    #[allow(clippy::too_many_arguments)] // Python's keyword arguments
    #[pyo3(signature = (*, graph = "connectivities", resolution = None, n_iterations = None, seed, into = None, restrict_to = None))]
    fn leiden(
        &self,
        py: Python<'_>,
        graph: &str,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        resolution: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_iterations: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        into: Option<&str>,
        #[gen_stub(override_type(
            type_repr = "tuple[builtins.str, collections.abc.Sequence[builtins.str]] | None",
            imports = ("collections.abc",)
        ))]
        restrict_to: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let n_iterations = chain::n_iterations(py, "leiden", n_iterations)?;
        self.cluster(
            py,
            ClusterMethod::Leiden,
            graph,
            resolution,
            n_iterations,
            seed,
            into,
            restrict_to,
        )
    }

    /// Cluster the cells of a cell graph with Louvain (scanpy's ``louvain``).
    ///
    /// Adds the cell column ``into``: one cluster label per cell.
    ///
    /// Parameters
    /// ----------
    /// graph : str, default="connectivities"
    ///     The cell graph clustered, such as the connectivities ``neighbors`` declares.
    /// resolution : float, default=1.0
    ///     Higher values give more, smaller clusters.
    /// seed : int
    ///     Seed of the random steps (R7, R11: the same seed gives the same clusters).
    /// into : str or None, default=None
    ///     The cell column written; ``None`` for ``"louvain"``, or ``"louvain_R"`` with
    ///     ``restrict_to``.
    /// restrict_to : tuple of (str, list of str) or None, default=None
    ///     Cluster only some cells again: a cell column of labels and the labels whose cells
    ///     are clustered, together, on the part of the graph between them. Their new label is
    ///     the old one, a comma and a number (``"3,0"``, ``"3,1"``; of several labels
    ///     ``"3-4,0"``), number 0 the largest cluster. The other cells keep their label (a
    ///     missing one stays missing). ``None`` clusters every cell.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``resolution`` is not positive, ``seed`` is not an int of 0 or
    ///     more, ``into`` is not a valid column name, or ``restrict_to`` is not a column of
    ///     labels with a list of different labels; when collected, no cell has
    ///     a label, or a new label is already the label of another cell.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the cell column
    ///     ``"louvain"`` (``"louvain_R"`` with ``restrict_to``); pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``graph`` is not a cell graph of the plan.
    /// ResolutionError
    ///     ``CP-E210``: the column of ``restrict_to`` is not a cell column of the plan.
    ///     ``CP-E214`` (when collected): no cell has one of its labels.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> atlas = atlas.neighbors(n_neighbors=2).louvain(seed=0)
    /// >>> print(str(atlas).splitlines()[0])
    /// LOUVAIN "connectivities" -> "louvain" resolution=1 seed=0
    /// >>> atlas = atlas.louvain(restrict_to=("louvain", ["0"]), seed=0)
    /// >>> print(str(atlas).splitlines()[0])
    /// LOUVAIN "connectivities" -> "louvain_R" resolution=1 seed=0 restrict_to="louvain" in ["0"]
    #[pyo3(signature = (*, graph = "connectivities", resolution = None, seed, into = None, restrict_to = None))]
    fn louvain(
        &self,
        py: Python<'_>,
        graph: &str,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        resolution: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        into: Option<&str>,
        #[gen_stub(override_type(
            type_repr = "tuple[builtins.str, collections.abc.Sequence[builtins.str]] | None",
            imports = ("collections.abc",)
        ))]
        restrict_to: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        self.cluster(
            py,
            ClusterMethod::Louvain,
            graph,
            resolution,
            None,
            seed,
            into,
            restrict_to,
        )
    }

    /// Lay the cells of a cell graph out in a few dimensions (scanpy's ``umap``).
    ///
    /// Adds the cell embedding ``into`` (``float32``, ``n_components`` wide).
    ///
    /// Parameters
    /// ----------
    /// graph : str, default="connectivities"
    ///     The cell graph laid out, such as the connectivities ``neighbors`` declares.
    /// into : str or None, default=None
    ///     The cell embedding written; ``None`` for ``"X_umap"``.
    /// n_components : int, default=2
    ///     Dimensions of the layout (1 to 100).
    /// min_dist : float, default=0.5
    ///     The smallest distance between points of the layout (at most ``spread``).
    /// spread : float, default=1.0
    ///     The scale of the layout's distances.
    /// n_epochs : int or None, default=None
    ///     Epochs of the optimisation; ``None`` for scanpy's default.
    /// alpha : float, default=1.0
    ///     The initial learning rate.
    /// gamma : float, default=1.0
    ///     The weight of the negative samples (repulsion).
    /// negative_sample_rate : int, default=5
    ///     Negative samples per positive sample.
    /// init : {"spectral", "random"}, default="spectral"
    ///     Where the layout starts.
    /// seed : int
    ///     Seed of the random steps (R7, R11).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an argument out of range (``n_components`` from 1 to 100,
    ///     positive ``spread`` and ``alpha``, ``min_dist`` from 0 to ``spread``), an
    ///     unknown ``init``, or an ``into`` that is not a valid embedding name.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the embedding
    ///     ``"X_umap"``; pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``graph`` is not a cell graph of the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> atlas = atlas.neighbors(n_neighbors=2).umap(seed=0)
    /// >>> print(str(atlas).splitlines()[0])
    /// UMAP "connectivities" -> "X_umap" n_components=2 min_dist=0.5 spread=1 n_epochs=auto alpha=1 gamma=1 negative_sample_rate=5 init=Spectral seed=0
    #[pyo3(signature = (
        *,
        graph = "connectivities",
        into = None,
        n_components = None,
        min_dist = None,
        spread = None,
        n_epochs = None,
        alpha = None,
        gamma = None,
        negative_sample_rate = None,
        init = "spectral",
        seed
    ))]
    #[allow(clippy::too_many_arguments)]
    fn umap(
        &self,
        py: Python<'_>,
        graph: &str,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_dist: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        spread: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_epochs: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] alpha: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] gamma: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        negative_sample_rate: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"spectral\", \"random\"]", imports = ("typing",)))]
        init: &str,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<Self> {
        let defaults = Umap::default();
        let float = |parameter: &str, value, default: f64| {
            chain::optional_float(py, "umap", parameter, value)
                .map(|value| value.unwrap_or(default))
        };
        let parameters = Umap {
            graph: graph.to_owned(),
            n_components: chain::optional_integer(py, "umap", "n_components", n_components, 1)?
                .unwrap_or(defaults.n_components),
            min_dist: float("min_dist", min_dist, defaults.min_dist)?,
            spread: float("spread", spread, defaults.spread)?,
            n_epochs: chain::optional_integer(py, "umap", "n_epochs", n_epochs, 0)?,
            alpha: float("alpha", alpha, defaults.alpha)?,
            gamma: float("gamma", gamma, defaults.gamma)?,
            negative_sample_rate: chain::optional_integer(
                py,
                "umap",
                "negative_sample_rate",
                negative_sample_rate,
                0,
            )?
            .unwrap_or(defaults.negative_sample_rate),
            init: chain::umap_init(init).map_err(|error| to_py_err(py, &error))?,
            seed: chain::integer(py, "umap", "seed", seed, 0)?,
            into: (self.plan.into_or_default(ChainStep::Umap, into))
                .map_err(|error| to_py_err(py, &error))?,
        };
        self.derive(py, self.plan.umap(parameters))
    }

    /// Lay out the cells of an embedding with t-SNE (scanpy's ``tsne``).
    ///
    /// Adds the cell embedding ``into``. Barnes-Hut t-SNE as scikit-learn's, which
    /// scanpy runs, with the number of epochs and the learning rate of openTSNE. The
    /// neighbours are searched in the embedding itself, about three times
    /// ``perplexity`` for each cell, so no ``neighbors`` step is needed. The layout is
    /// the same on any number of threads. Positions are not comparable between runs
    /// with other data or another seed; who is near whom is.
    ///
    /// Parameters
    /// ----------
    /// embedding : str or None, default=None
    ///     The cell embedding laid out. ``None`` takes the one the last ``pca`` or
    ///     ``lsi`` of the plan wrote, else the atlas's ``"X_pca"``.
    /// into : str or None, default=None
    ///     The cell embedding written; ``None`` writes ``"X_tsne"``, scanpy's name.
    /// n_components : int or None, default=None
    ///     Dimensions of the layout, 2 or 3; ``None`` for 2.
    /// perplexity : float or None, default=None
    ///     About the number of neighbours each cell attends to, below the number of
    ///     cells; ``None`` for scanpy's 30.
    /// metric : {"euclidean", "cosine"}, default="euclidean"
    ///     The distance in the embedding.
    /// search : {"exact", "approximate"}, default="exact"
    ///     The neighbour search, as in ``neighbors``.
    /// early_exaggeration : float or None, default=None
    ///     The factor on the attraction in the first 250 epochs, at least 1; ``None``
    ///     for scanpy's 12.
    /// learning_rate : float or None, default=None
    ///     The step size, on scikit-learn's scale; ``None`` for a quarter of the number
    ///     of cells over the exaggeration in force, at least 50. scanpy's default is
    ///     1000 for any data.
    /// n_epochs : int or None, default=None
    ///     Epochs in all, the 250 exaggerated ones included, at least 250; ``None``
    ///     for openTSNE's 750.
    /// init : {"pca", "random"}, default="pca"
    ///     Start from the first principal components of the embedding, or at random.
    /// seed : int
    ///     Seed of the start and of an approximate search (R7, R11); required.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an argument out of its range, or no ``embedding`` when no
    ///     ``pca`` or ``lsi`` of the plan wrote one and it has no ``"X_pca"``. When the
    ///     plan runs: ``perplexity`` is not below the number of cells reaching this
    ///     step, or a value of the embedding is not finite.
    /// MissingMemberError
    ///     ``CP-E109``: ``embedding`` is not a cell embedding of the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> print(str(atlas.tsne(perplexity=1.5, seed=0)).splitlines()[0])
    /// TSNE "pca" -> "X_tsne" n_components=2 perplexity=1.5 metric=Euclidean search=Exact early_exaggeration=12 learning_rate=auto n_epochs=750 init=Pca seed=0
    #[pyo3(signature = (
        embedding = None,
        /,
        *,
        into = None,
        n_components = None,
        perplexity = None,
        metric = "euclidean",
        search = "exact",
        early_exaggeration = None,
        learning_rate = None,
        n_epochs = None,
        init = "pca",
        seed
    ))]
    #[allow(clippy::too_many_arguments)]
    fn tsne(
        &self,
        py: Python<'_>,
        embedding: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        perplexity: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"euclidean\", \"cosine\"]", imports = ("typing",)))]
        metric: &str,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"exact\", \"approximate\"]", imports = ("typing",)))]
        search: &str,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        early_exaggeration: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        learning_rate: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_epochs: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"pca\", \"random\"]", imports = ("typing",)))]
        init: &str,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<Self> {
        let n_components = chain::optional_integer(py, "tsne", "n_components", n_components, 1)?;
        let perplexity = chain::optional_float(py, "tsne", "perplexity", perplexity)?;
        let exaggeration =
            chain::optional_float(py, "tsne", "early_exaggeration", early_exaggeration)?;
        let learning_rate = chain::optional_float(py, "tsne", "learning_rate", learning_rate)?;
        let n_epochs = chain::optional_integer(py, "tsne", "n_epochs", n_epochs, 0)?;
        let seed = chain::integer(py, "tsne", "seed", seed, 0)?;
        let plan = (|| {
            let defaults = Tsne::new(&self.plan.embedding_or_default("tsne", embedding)?);
            self.plan.tsne(Tsne {
                n_components: n_components.unwrap_or(defaults.n_components),
                perplexity: perplexity.unwrap_or(defaults.perplexity),
                metric: chain::metric("tsne", metric)?,
                search: chain::search("tsne", search)?,
                early_exaggeration: exaggeration.unwrap_or(defaults.early_exaggeration),
                learning_rate,
                n_epochs: n_epochs.unwrap_or(defaults.n_epochs),
                init: chain::tsne_init(init)?,
                seed,
                into: self.plan.into_or_default(ChainStep::Tsne, into)?,
                ..defaults
            })
        })();
        self.derive(py, plan)
    }

    /// Compute the diffusion map of a cell graph (scanpy's ``diffmap``).
    ///
    /// Adds the cell embedding ``into`` (``float32``, ``n_components`` wide): the
    /// eigenvectors of the graph's transition matrix, by falling eigenvalue. The first
    /// column (index 0) is the steady state and says nothing about the cells: plot from
    /// column 1. ``dpt`` orders the cells along the map.
    ///
    /// Parameters
    /// ----------
    /// graph : str, default="connectivities"
    ///     The cell graph, such as the connectivities ``neighbors`` declares.
    /// into : str or None, default=None
    ///     The cell embedding written; ``None`` for ``"X_diffmap"``.
    /// n_components : int, default=15
    ///     Components kept, the steady state included (scanpy's ``n_comps``; 3 to 100,
    ///     and fewer than the cells).
    /// seed : int
    ///     Seed of the eigensolver's start (R7, R11). It decides the coordinates only
    ///     where eigenvalues repeat, as in a graph of several separate parts.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``n_components`` out of range, or an ``into`` that is not a valid
    ///     embedding name; when the plan runs, a graph that is not symmetric or too few
    ///     cells.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the embedding
    ///     ``"X_diffmap"``; pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``graph`` is not a cell graph of the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> atlas = atlas.neighbors(n_neighbors=2).diffmap(seed=0)
    /// >>> print(str(atlas).splitlines()[0])
    /// DIFFMAP "connectivities" -> "X_diffmap" n_components=15 seed=0
    #[pyo3(signature = (*, graph = "connectivities", into = None, n_components = None, seed))]
    fn diffmap(
        &self,
        py: Python<'_>,
        graph: &str,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<Self> {
        let parameters = Diffmap {
            graph: graph.to_owned(),
            n_components: chain::optional_integer(py, "diffmap", "n_components", n_components, 1)?
                .unwrap_or(Diffmap::default().n_components),
            seed: chain::integer(py, "diffmap", "seed", seed, 0)?,
            into: (self.plan.into_or_default(ChainStep::Diffmap, into))
                .map_err(|error| to_py_err(py, &error))?,
        };
        self.derive(py, self.plan.diffmap(parameters))
    }

    /// Order cells by diffusion pseudotime from a root cell (scanpy's ``dpt``).
    ///
    /// Adds the cell column ``into`` (``float32``): each cell's distance from the root
    /// along the diffusion map, 0 at the root and 1 at the farthest cell. A cell in a part
    /// of the graph the root is not connected to gets infinity, as in scanpy.
    ///
    /// Parameters
    /// ----------
    /// root : str
    ///     The ``cell_id`` of the root cell, where the process starts (scanpy's
    ///     ``uns["iroot"]``, by ID instead of position).
    /// graph : str, default="connectivities"
    ///     The cell graph the diffusion map was computed on.
    /// embedding : str, default="X_diffmap"
    ///     The diffusion map, as ``diffmap`` writes it (or scanpy, in a file read).
    /// into : str or None, default=None
    ///     The cell column written; ``None`` for ``"dpt_pseudotime"``.
    /// n_components : int, default=10
    ///     Leading components used, the steady state included (scanpy's ``n_dcs``).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``n_components`` is 0 or more than the diffusion map has, or
    ///     ``into`` is not a valid column name; when the plan runs, an ``embedding``
    ///     that is not a diffusion map of ``graph``.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the cell column
    ///     ``"dpt_pseudotime"``; pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``graph`` or ``embedding`` is not one of the plan; call
    ///     ``diffmap`` first.
    /// ResolutionError
    ///     ``CP-E210``: when the plan runs, no cell has the ID ``root``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> atlas = atlas.neighbors(n_neighbors=2).diffmap(seed=0).dpt("AAAC-1")
    /// >>> print(str(atlas).splitlines()[0])
    /// DPT "X_diffmap" on "connectivities" -> "dpt_pseudotime" root="AAAC-1" n_components=10
    #[pyo3(signature = (
        root,
        *,
        graph = "connectivities",
        embedding = "X_diffmap",
        into = None,
        n_components = None
    ))]
    fn dpt(
        &self,
        py: Python<'_>,
        root: &str,
        graph: &str,
        embedding: &str,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let defaults = Dpt::new(root);
        let parameters = Dpt {
            graph: graph.to_owned(),
            embedding: embedding.to_owned(),
            n_components: chain::optional_integer(py, "dpt", "n_components", n_components, 1)?
                .unwrap_or(defaults.n_components),
            into: (self.plan.into_or_default(ChainStep::Dpt, into))
                .map_err(|error| to_py_err(py, &error))?,
            ..defaults
        };
        self.derive(py, self.plan.dpt(parameters))
    }

    /// Average the spliced and unspliced counts over each cell's neighbours (scVelo's
    /// ``pp.moments``), the first step of RNA velocity.
    ///
    /// Adds the layers ``"Ms"`` and ``"Mu"`` (``float32``): for each cell and feature, the
    /// mean of the layer over the cell itself and its neighbours in ``graph``, each with
    /// the same weight. Later steps still read the layer they did before.
    ///
    /// Both layers must be scaled to one total per cell first, not log-transformed: call
    /// ``normalize_total`` for each, before features or cells are filtered. The steps are
    /// in the how-to "RNA velocity".
    ///
    /// The two layers' stored values are held in memory while the plan runs. ``Ms`` and
    /// ``Mu`` hold far more values than the counts and are made a block at a time, again in
    /// every step that reads them: write them to a store if you use them often, and keep
    /// only the features you need.
    ///
    /// Parameters
    /// ----------
    /// spliced : str, default="spliced"
    ///     The layer of spliced counts, normalised.
    /// unspliced : str, default="unspliced"
    ///     The layer of unspliced counts, normalised.
    /// graph : str, default="connectivities"
    ///     The cell graph whose edges with a weight above 0 are the neighbours, as
    ///     ``neighbors`` declares it. scVelo uses 30 neighbours: ``n_neighbors=30``.
    /// spliced_into : str or None, default=None
    ///     The layer of spliced means written; ``None`` for ``"Ms"``.
    /// unspliced_into : str or None, default=None
    ///     The layer of unspliced means written; ``None`` for ``"Mu"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: ``spliced``, ``unspliced`` or ``graph`` is not in the plan; the
    ///     error names it.
    /// PlanError
    ///     ``CP-E215``: a layer holds integer counts (scale it with ``normalize_total``
    ///     first), ``spliced`` and ``unspliced`` are one layer, ``graph`` is a graph of
    ///     distances, or an output name is not valid; when the plan runs, a layer holds a
    ///     value that is negative or not finite.
    ///     ``CP-E220``: an output name is ``None`` and the plan already has the layer
    ///     ``"Ms"`` or ``"Mu"``; pass the name to replace it.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(layer="counts", into="spliced")
    /// >>> atlas = atlas.normalize_total(layer="counts", into="unspliced", target_sum=1.0)
    /// >>> atlas = atlas.pca(layer="counts", n_components=1, seed=0).neighbors(n_neighbors=2)
    /// >>> atlas = atlas.velocity_moments()
    /// >>> print(str(atlas).splitlines()[0])
    /// VELOCITY_MOMENTS "spliced", "unspliced" on "connectivities" -> "Ms", "Mu"
    /// >>> atlas.layers
    /// ['counts', 'spliced', 'unspliced', 'Ms', 'Mu']
    #[pyo3(signature = (
        *,
        spliced = "spliced",
        unspliced = "unspliced",
        graph = "connectivities",
        spliced_into = None,
        unspliced_into = None
    ))]
    fn velocity_moments(
        &self,
        py: Python<'_>,
        spliced: &str,
        unspliced: &str,
        graph: &str,
        spliced_into: Option<&str>,
        unspliced_into: Option<&str>,
    ) -> PyResult<Self> {
        let into = |step, into| {
            (self.plan.into_or_default(step, into)).map_err(|error| to_py_err(py, &error))
        };
        let params = VelocityMoments {
            spliced: spliced.to_owned(),
            unspliced: unspliced.to_owned(),
            graph: graph.to_owned(),
            spliced_into: into(ChainStep::SplicedMoments, spliced_into)?,
            unspliced_into: into(ChainStep::UnsplicedMoments, unspliced_into)?,
        };
        self.derive(py, self.plan.velocity_moments(params))
    }

    /// Estimate RNA velocities with the steady-state model (scVelo's ``tl.velocity`` with
    /// ``mode="deterministic"``).
    ///
    /// For each feature a line ``unspliced = gamma * spliced`` is fitted on the cells with
    /// the highest moments, which are taken to be in a steady state. A cell's velocity is
    /// how far its unspliced moment lies above the line (the feature is being switched on)
    /// or below it (off).
    ///
    /// Adds the layer ``into`` (``float32``), with a value for every feature, and the
    /// feature columns ``into + "_gamma"`` (``Float64``, the slope of the line: the
    /// degradation rate relative to that of splicing), ``into + "_r2"`` (``Float64``, the
    /// share of the variance over all cells that the line explains; it can be negative) and
    /// ``into + "_genes"`` (``Boolean``, the features to use in later steps). Later steps
    /// still read the layer they did before. scVelo's own default is another model,
    /// ``mode="stochastic"``, which gives other values.
    ///
    /// The moments are read three times, then once more to write the velocities.
    ///
    /// Parameters
    /// ----------
    /// spliced : str, default="Ms"
    ///     The layer of spliced moments, as ``velocity_moments`` writes it.
    /// unspliced : str, default="Mu"
    ///     The layer of unspliced moments.
    /// into : str or None, default=None
    ///     The layer written, and the start of the feature columns' names; ``None`` for
    ///     ``"velocity"``.
    /// percentile : float, default=95.0
    ///     The line is fitted on the cells at or above this percentile of the feature's
    ///     two moments, each divided by its largest value and added up; ``0`` fits it on
    ///     every cell.
    /// min_r2 : float, default=0.01
    ///     A velocity gene has a ``_r2`` above this.
    /// min_ratio : float, default=0.01
    ///     A velocity gene has a ``_gamma`` above this.
    /// features : FeatureExpr[Boolean] or "auto" or None, default="auto"
    ///     The features that can be velocity genes: a predicate on feature columns; ``None``
    ///     for every feature. ``"auto"`` is scVelo's ``use_highly_variable=True``:
    ///     ``feature_column("highly_variable")`` when the plan has that feature column at
    ///     this step, else every feature. It is resolved now, as in ``pca``. Only ``_genes``
    ///     depends on it.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: ``spliced`` or ``unspliced`` is not in the plan; the error names
    ///     it. Call ``velocity_moments`` first.
    /// PlanError
    ///     ``CP-E215``: ``percentile`` is not from 0 to 100, ``min_r2`` or ``min_ratio`` is
    ///     not finite, ``spliced`` and ``unspliced`` are one layer, or ``into`` is not a
    ///     valid name; when the plan runs, a layer holds a value that is negative or not
    ///     finite.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"velocity"`` or one of its feature columns; pass ``into=`` to replace them.
    /// ExpressionError
    ///     ``CP-E205``: ``features`` is not ``"auto"``, a ``FeatureExpr`` or ``None``, is
    ///     not boolean, or reads more than feature columns.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(layer="counts", into="spliced")
    /// >>> atlas = atlas.normalize_total(layer="counts", into="unspliced", target_sum=1.0)
    /// >>> atlas = atlas.pca(layer="counts", n_components=1, seed=0).neighbors(n_neighbors=2)
    /// >>> atlas = atlas.velocity_moments().velocity()
    /// >>> print(str(atlas).splitlines()[0])
    /// VELOCITY "Ms", "Mu" -> "velocity" percentile=95 min_r2=0.01 min_ratio=0.01
    /// >>> atlas.features.to_polars().columns[-3:]
    /// ['velocity_gamma', 'velocity_r2', 'velocity_genes']
    #[pyo3(signature = (
        *,
        spliced = "Ms",
        unspliced = "Mu",
        into = None,
        percentile = None,
        min_r2 = None,
        min_ratio = None,
        features = VelocityFeatures(PcaFeatures::Auto)
    ))]
    #[allow(clippy::too_many_arguments)] // the model's parameters
    fn velocity(
        &self,
        py: Python<'_>,
        spliced: &str,
        unspliced: &str,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        percentile: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_r2: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_ratio: Option<&Bound<'_, PyAny>>,
        features: VelocityFeatures,
    ) -> PyResult<Self> {
        const METHOD: &str = "velocity";
        let defaults = Velocity::default();
        let float = |parameter, value, default| {
            chain::optional_float(py, METHOD, parameter, value)
                .map(|value| value.unwrap_or(default))
        };
        let params = Velocity {
            spliced: spliced.to_owned(),
            unspliced: unspliced.to_owned(),
            into: (self.plan.into_or_default(ChainStep::Velocity, into))
                .map_err(|error| to_py_err(py, &error))?,
            percentile: float("percentile", percentile, defaults.percentile)?,
            min_r2: float("min_r2", min_r2, defaults.min_r2)?,
            min_ratio: float("min_ratio", min_ratio, defaults.min_ratio)?,
            features: features.0.resolve(&self.plan),
        };
        self.derive(py, self.plan.velocity(params))
    }

    /// Group the cells into many small groups, metacells, by e-means (opt-in).
    ///
    /// Adds the cell column ``into`` (each cell's metacell, ``"0"`` to
    /// ``str(n_metacells - 1)``, as cluster labels) and the cell embedding
    /// ``into + "_centroids"`` (each cell's row is its metacell's centroid, so every
    /// sink stores it as any embedding). e-means is the mini-batch k-means of Bessa et
    /// al. (arXiv 2611.09501): ``n_metacells`` random cells start the centroids, each
    /// epoch visits the cells in a shuffled order in batches, every centroid is a
    /// running mean updated with a cosine-scheduled step, and nearly empty groups take
    /// half of a large one. After the last epoch every cell joins its nearest centroid
    /// once more, and the centroids then become the means of their cells, so a few
    /// cells can lie nearer to another metacell's final centroid. Three epochs reach the
    /// training error of Lloyd's k-means at 25 iterations on pbmc3k and 50,000 cells
    /// (n/50 and n/200 metacells). Only this method adds it: no default or other step
    /// does, and Leiden and Louvain stay the clustering. The run holds the embedding in
    /// memory.
    ///
    /// Parameters
    /// ----------
    /// embedding : str or None, default=None
    ///     The cell embedding grouped, such as the ``into`` of ``pca``; ``None`` for the
    ///     one the latest ``pca`` or ``lsi`` of the plan wrote, else ``"X_pca"``.
    /// n_metacells : int
    ///     The number of metacells, from 1 to the number of cells (n/50 to n/500 is
    ///     typical).
    /// n_components : int or None, default=None
    ///     Use the first this many columns of the embedding; ``None`` uses all.
    /// epochs : int, default=3
    ///     Passes over the cells, 1 to 25.
    /// seed : int
    ///     Seed of the initial cells, the batch order and the regrouping (R7, R11: the
    ///     same seed gives the same metacells on any number of threads).
    /// into : str or None, default=None
    ///     The cell column written; ``None`` for ``"metacells"``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``n_metacells`` below 1 or above the cells (when the plan runs if
    ///     the count is not known before), ``n_components`` out of range, ``epochs``
    ///     outside 1 to 25, ``seed`` not an int of 0 or more, an ``into`` that is not
    ///     a valid column name or whose centroid embedding would replace ``embedding``,
    ///     or no ``embedding`` when no ``pca`` or ``lsi`` of the plan wrote one and it has no
    ///     ``"X_pca"``.
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the cell column
    ///     ``"metacells"`` or the embedding ``"metacells_centroids"``.
    /// MissingMemberError
    ///     ``CP-E109``: ``embedding`` is not a cell embedding of the plan.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> print(atlas.metacells(n_metacells=1, seed=0))
    /// METACELLS "pca" -> "metacells", "metacells_centroids" n_metacells=1 epochs=3 seed=0
    /// PCA "counts" -> "pca" n_components=1 seed=0
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (
        embedding = None,
        /,
        *,
        n_metacells,
        n_components = None,
        epochs = None,
        seed,
        into = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn metacells(
        &self,
        py: Python<'_>,
        embedding: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] n_metacells: &Bound<
            '_,
            PyAny,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] epochs: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        into: Option<&str>,
    ) -> PyResult<Self> {
        const METHOD: &str = "metacells";
        let n_metacells = chain::integer(py, METHOD, "n_metacells", n_metacells, 0)?;
        let n_components = chain::optional_integer(py, METHOD, "n_components", n_components, 1)?;
        let epochs = chain::optional_integer(py, METHOD, "epochs", epochs, 0)?.unwrap_or(3);
        let seed = chain::integer(py, METHOD, "seed", seed, 0)?;
        let parameters = (|| {
            Ok::<_, CytoplexError>(Metacells {
                embedding: self.plan.embedding_or_default(METHOD, embedding)?,
                n_components,
                n_metacells,
                epochs,
                seed,
                into: self.plan.into_or_default(ChainStep::Metacells, into)?,
            })
        })();
        self.derive(
            py,
            parameters.and_then(|parameters| self.plan.metacells(parameters)),
        )
    }

    /// Correct a cell embedding for batch effects with Harmony (scanpy's
    /// ``external.pp.harmony_integrate``, run natively).
    ///
    /// Adds the cell embedding ``into`` (``float32``, as wide as ``embedding``): the
    /// cells of ``embedding`` corrected for the batches of the cell column ``key``, as
    /// harmonypy 2 corrects them (``run_harmony`` with its defaults, the algorithm of R's
    /// harmony 2). The cells are soft-clustered on the unit sphere with a penalty
    /// that favours clusters mixing the batches; in each cluster a ridge regression on
    /// the batches gives each batch a direction, and every cell moves against its
    /// batch's directions, weighted by its cluster assignments. Rounds repeat until the
    /// objective settles. Needs no extra package; scVI and scANVI stay with
    /// ``with_embedding`` (task 6.11). The run holds the embedding in memory (cells x
    /// components ``float32``, plus cells x ``n_clusters`` assignments and distances).
    ///
    /// Parameters
    /// ----------
    /// key : str
    ///     The cell column naming each cell's batch (any type, compared as text; no
    ///     nulls).
    /// embedding : str or None, default=None
    ///     The cell embedding corrected (scanpy's ``basis``); ``None`` for the one the
    ///     latest ``pca`` or ``lsi`` of the plan wrote, else ``"X_pca"``.
    /// n_clusters : int or None, default=None
    ///     The number of soft clusters; ``None`` for ``min(round(n_cells / 30), 100)``.
    /// theta : float, default=2.0
    ///     The diversity penalty, the same for every batch (0 turns it off).
    /// sigma : float, default=0.1
    ///     The width of the soft clustering's kernel (positive).
    /// alpha : float, default=0.2
    ///     The ridge penalty of a batch in a cluster is ``alpha`` times its expected
    ///     weight there.
    /// block_size : float, default=0.05
    ///     The share of the cells reassigned at once, in (0, 1].
    /// max_iter_harmony : int, default=10
    ///     The most correction rounds (1 to 1000).
    /// max_iter_kmeans : int, default=4
    ///     The most clustering rounds per correction (1 to 1000).
    /// epsilon_cluster : float, default=1e-3
    ///     The clustering stops when its objective changes by less than this
    ///     (relative, over a window of 3 rounds).
    /// epsilon_harmony : float, default=1e-2
    ///     Harmony stops when a round lowers its objective by less than this
    ///     (relative).
    /// seed : int
    ///     Seed of the initial centroids and the update order (R7, R11: the same seed
    ///     gives the same embedding on any number of threads), 0 to 2^32 - 1. It draws
    ///     what harmonypy's ``random_state`` draws on macOS.
    /// into : str or None, default=None
    ///     The cell embedding written; ``None`` for ``"X_pca_harmony"`` (scanpy's
    ///     ``adjusted_basis``).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an argument out of range (``n_clusters`` from 1 to the cells,
    ///     ``theta``, ``alpha`` and the tolerances finite and not negative, ``sigma``
    ///     positive, ``block_size`` in (0, 1], iterations from 1 to 1000, ``seed`` below
    ///     2^32), an ``into`` that is not a valid embedding name, no ``embedding`` when
    ///     no ``pca`` of the plan wrote one and it has no ``"X_pca"``; when the plan
    ///     runs, a cell without a batch, a value that is not finite, or a default
    ///     cluster count of 0 (fewer than 15 cells).
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the embedding
    ///     ``"X_pca_harmony"``; pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``embedding`` is not a cell embedding of the plan, or ``key``
    ///     is not a cell column.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> atlas = atlas.with_cells(sample=cell_column("cell_id"))
    /// >>> print(str(atlas.harmony_integrate("sample", seed=0)).splitlines()[0])
    /// HARMONY "pca" by "sample" -> "X_pca_harmony" n_clusters=auto theta=2 sigma=0.1 alpha=0.2 block_size=0.05 max_iter_harmony=10 max_iter_kmeans=4 epsilon_cluster=0.001 epsilon_harmony=0.01 seed=0
    #[pyo3(signature = (
        key,
        embedding = None,
        /,
        *,
        n_clusters = None,
        theta = None,
        sigma = None,
        alpha = None,
        block_size = None,
        max_iter_harmony = None,
        max_iter_kmeans = None,
        epsilon_cluster = None,
        epsilon_harmony = None,
        seed,
        into = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn harmony_integrate(
        &self,
        py: Python<'_>,
        key: &str,
        embedding: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_clusters: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] theta: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] sigma: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))] alpha: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        block_size: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        max_iter_harmony: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        max_iter_kmeans: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        epsilon_cluster: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        epsilon_harmony: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        into: Option<&str>,
    ) -> PyResult<Self> {
        const METHOD: &str = "harmony_integrate";
        let defaults = HarmonyIntegrate::new(key, "X_pca");
        let float = |parameter: &str, value, default: f64| {
            chain::optional_float(py, METHOD, parameter, value)
                .map(|value| value.unwrap_or(default))
        };
        let iterations = |parameter: &str, value, default: u64| {
            chain::optional_integer(py, METHOD, parameter, value, 0)
                .map(|value| value.unwrap_or(default))
        };
        let n_clusters = chain::optional_integer(py, METHOD, "n_clusters", n_clusters, 0)?;
        let theta = float("theta", theta, defaults.theta)?;
        let sigma = float("sigma", sigma, defaults.sigma)?;
        let alpha = float("alpha", alpha, defaults.alpha)?;
        let block_size = float("block_size", block_size, defaults.block_size)?;
        let max_iter_harmony = iterations(
            "max_iter_harmony",
            max_iter_harmony,
            defaults.max_iter_harmony,
        )?;
        let max_iter_kmeans =
            iterations("max_iter_kmeans", max_iter_kmeans, defaults.max_iter_kmeans)?;
        let epsilon_cluster = float("epsilon_cluster", epsilon_cluster, defaults.epsilon_cluster)?;
        let epsilon_harmony = float("epsilon_harmony", epsilon_harmony, defaults.epsilon_harmony)?;
        let seed = chain::integer(py, METHOD, "seed", seed, 0)?;
        let parameters = (|| {
            Ok::<_, CytoplexError>(HarmonyIntegrate {
                embedding: self.plan.embedding_or_default(METHOD, embedding)?,
                n_clusters,
                theta,
                sigma,
                alpha,
                block_size,
                max_iter_harmony,
                max_iter_kmeans,
                epsilon_cluster,
                epsilon_harmony,
                seed,
                into: self
                    .plan
                    .into_or_default(ChainStep::HarmonyIntegrate, into)?,
                ..defaults
            })
        })();
        self.derive(
            py,
            parameters.and_then(|parameters| self.plan.harmony_integrate(parameters)),
        )
    }

    /// Aggregate the cells by one or more cell columns: a new atlas whose cells are
    /// the groups.
    ///
    /// Each distinct value of ``by`` (a metacell label, a cluster, a sample) becomes
    /// one cell, holding its cells of ``layer`` combined by ``how``: pseudobulk counts
    /// with ``how="sum"``, as scanpy's ``sc.get.aggregate(adata, by, func="sum")``. With
    /// a list of columns (``["sample", "condition", "cell_type"]``), each combination
    /// of their values some cell has is a group, named by the values joined with
    /// ``"_"`` (``"s1_ctrl_B"``), as scanpy names them. The new atlas's cell table has
    /// ``cell_id`` (the group name), each column of ``by`` and ``n_cells`` (the cells
    /// in the group: drop small groups with ``filter(cell_column("n_cells") >= 10)``);
    /// its one layer, named ``layer``, holds the sums (sparse); its feature table is this
    /// plan's, without the columns computed from the cells, which the groups replace:
    /// those of ``highly_variable_genes`` (``highly_variable``, ``means``, ...) and those
    /// ``with_features`` computes from a layer or from such a column, in this plan or in
    /// the store it scans. Imported and joined columns stay. A store written by cytoplex
    /// 0.3 or older does not mark all of them, so there those of ``highly_variable_genes``
    /// stay until it runs again. To keep only the variable genes, filter on
    /// ``feature_column("highly_variable")`` before this step; for statistics of the
    /// groups, run ``highly_variable_genes`` again after it. When ``by`` is one column and
    /// the plan has the cell embedding ``by + "_centroids"`` (what ``metacells(into=by)``
    /// writes) it is carried over, one row per group, and ``neighbors`` searches it by
    /// default. Every later step (``neighbors``, ``leiden``, ``rank_genes_groups``,
    /// ``deseq2``, the sinks) runs on the groups as on any atlas.
    ///
    /// Groups come in scanpy's order: a categorical column's category order (cluster
    /// labels ``"0"``, ``"1"``, ..., ``"10"``), a string column sorted, an integer one
    /// by value; several columns by the first, then the next. Cells with a null in
    /// ``by`` are in no group; a value or combination no cell has is no group. The cell count is known only when the plan runs: ``explain()`` shows its
    /// upper bound (the cells, or ``n_metacells`` for a ``metacells`` label), and
    /// ``estimate()`` prices the run at it. A run first runs this plan into a temporary
    /// store holding only what the aggregation reads, sums it there one cell block at
    /// a time in ``float64``, in cell order (integer counts sum exactly), and runs the
    /// later steps on the result; the sums are stored in the layer's dtype (``float32``
    /// rounded once), the means as ``float32``.
    ///
    /// Parameters
    /// ----------
    /// by : str or list of str
    ///     The cell column grouped by, or several whose combinations are the groups:
    ///     ``String``, ``Enum`` or integer columns, other than ``"n_cells"``.
    /// layer : str or None, default=None
    ///     The layer combined; ``None`` for the layer the latest step wrote, else the
    ///     default layer.
    /// how : {"sum", "mean"}, default="sum"
    ///     ``"sum"`` adds a group's values; ``"mean"`` divides the sum by its cells.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan whose cells are the groups; this one is unchanged. Nothing is
    ///     read or copied.
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210``: ``by`` is not a cell column of the plan (with close matches).
    ///     ``CP-E211``: ``layer`` is ``None`` and no step wrote a layer and the plan has
    ///     no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// StaleColumnError
    ///     ``CP-E301``: ``by`` is a stored derived column made stale by an earlier step.
    /// PlanError
    ///     ``CP-E215``: a column of ``by`` is a float or boolean column, or
    ///     ``"n_cells"``; ``by`` is empty or repeats a column; ``how`` is not ``"sum"``
    ///     or ``"mean"``.
    /// StoreInputError
    ///     ``CP-E128`` when the plan runs: a group named ``""`` (a cell ID is never
    ///     empty), a ``uint32`` sum beyond its range, or centroids that differ within a
    ///     group.
    /// DuplicateIdError
    ///     ``CP-E130`` when the plan runs: two combinations of several ``by`` columns
    ///     whose values join to one name with ``_``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).aggregate("cell_id", layer="counts")
    /// >>> print(atlas)
    /// AGGREGATE by="cell_id" "counts" how=sum (<= 2 cells x 3 features)
    /// SCAN "..." (2 cells x 3 features)
    /// >>> atlas.cells.names()
    /// ['cell_id', 'n_cells']
    /// >>> atlas.cells.to_polars()["n_cells"].to_list()
    /// [1, 1]
    #[pyo3(signature = (by, *, layer = None, how = "sum"))]
    fn aggregate(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.str | collections.abc.Sequence[builtins.str]", imports = ("builtins", "collections.abc")))]
        by: &Bound<'_, PyAny>,
        layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"sum\", \"mean\"]", imports = ("typing",)))]
        how: &str,
    ) -> PyResult<Self> {
        let by = match by.cast::<PyString>() {
            Ok(name) => vec![name.to_cow()?.into_owned()],
            Err(_) => chain::strings(py, "aggregate", "by", by)?,
        };
        let by: Vec<&str> = by.iter().map(String::as_str).collect();
        let plan = AggregateHow::parse(how).and_then(|how| self.plan.aggregate_by(&by, layer, how));
        self.derive(py, plan)
    }

    /// Alias of ``Atlas.aggregate``: combine the cells of each group into one cell.
    ///
    /// A short name, as Polars' ``agg``. It calls ``aggregate`` with the same arguments
    /// and builds the same plan, which ``explain()``, plan JSON and error messages show
    /// by the full name.
    ///
    /// Parameters
    /// ----------
    /// by : str or list of str
    ///     As in ``aggregate``.
    /// layer : str or None, default=None
    ///     As in ``aggregate``.
    /// how : {"sum", "mean"}, default="sum"
    ///     As in ``aggregate``.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan whose cells are the groups; this one is unchanged. Nothing is
    ///     read or copied.
    ///
    /// Raises
    /// ------
    /// ResolutionError, MissingMemberError, StaleColumnError, PlanError, StoreInputError, DuplicateIdError
    ///     As ``aggregate`` raises them.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).agg("cell_id", layer="counts")
    /// >>> print(atlas)
    /// AGGREGATE by="cell_id" "counts" how=sum (<= 2 cells x 3 features)
    /// SCAN "..." (2 cells x 3 features)
    #[pyo3(signature = (by, *, layer = None, how = "sum"))]
    fn agg(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.str | collections.abc.Sequence[builtins.str]", imports = ("builtins", "collections.abc")))]
        by: &Bound<'_, PyAny>,
        layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"sum\", \"mean\"]", imports = ("typing",)))]
        how: &str,
    ) -> PyResult<Self> {
        self.aggregate(py, by, layer, how)
    }

    /// Score every cell as a possible doublet (scanpy's ``pp.scrublet``).
    ///
    /// Adds two cell columns: the doublet score (``Float64``) and the call
    /// (``Boolean``), ``"doublet_score"`` and ``"predicted_doublet"`` unless ``into``
    /// names them. Each batch (all cells without ``batch_key``) runs scanpy's steps on
    /// its own: features in fewer than 3 cells and cells with fewer than 3 features are
    /// left out (their score and call are null), then the counts are normalised, the highly
    /// variable genes kept, doublets simulated from seeded random pairs of cells, the
    /// cells and doublets embedded by PCA, and each cell scored by the doublets among
    /// its nearest neighbours. The call compares the score to ``threshold``, or to
    /// scikit-image's ``threshold_minimum`` of the simulated doublets' scores (no
    /// doublet is called where it finds no threshold). The layer must hold raw counts.
    /// The run holds the layer in memory, as scanpy does.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer scored (raw counts); ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// batch_key : str or None, default=None
    ///     A cell column: each of its values is scored on its own.
    /// sim_doublet_ratio : float, default=2.0
    ///     Doublets simulated per cell.
    /// expected_doublet_rate : float, default=0.05
    ///     The expected share of doublets (above 0, below 1).
    /// stdev_doublet_rate : float, default=0.02
    ///     The uncertainty of ``expected_doublet_rate``.
    /// n_prin_comps : int, default=30
    ///     Principal components of the embedding (below the cells and the features kept).
    /// n_neighbors : int or None, default=None
    ///     Neighbours per cell; ``None`` for ``round(0.5 * sqrt(cells))``.
    /// threshold : float or None, default=None
    ///     The score above which a cell is called a doublet; ``None`` finds it.
    /// seed : int
    ///     Seed of the simulated doublets (R7, R11).
    /// into : tuple of (str, str) or None, default=None
    ///     The names of the score and call columns; ``None`` for scanpy's names.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an argument out of range (positive ``sim_doublet_ratio``,
    ///     ``expected_doublet_rate`` between 0 and 1, ``n_prin_comps`` and
    ///     ``n_neighbors`` of 1 or more, a finite ``threshold``), or invalid or equal
    ///     column names in ``into``. When the plan runs: ``n_prin_comps`` not below a
    ///     batch's cells and features kept, a batch of fewer than 2 scored cells or no
    ///     variable gene, a ``sim_doublet_ratio`` giving no doublet or more than the
    ///     pairs of cells, or a null batch.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// ResolutionError
    ///     ``CP-E210``: ``batch_key`` is not a cell column of the plan.
    ///
    /// Examples
    /// --------
    /// >>> print(str(scan(store).scrublet(layer="counts", seed=0)).splitlines()[0])
    /// SCRUBLET "counts" -> ["doublet_score", "predicted_doublet"] sim_doublet_ratio=2 expected_doublet_rate=0.05 stdev_doublet_rate=0.02 n_prin_comps=30 n_neighbors=auto threshold=auto seed=0
    #[pyo3(signature = (
        *,
        layer = None,
        batch_key = None,
        sim_doublet_ratio = None,
        expected_doublet_rate = None,
        stdev_doublet_rate = None,
        n_prin_comps = None,
        n_neighbors = None,
        threshold = None,
        seed,
        into = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn scrublet(
        &self,
        py: Python<'_>,
        layer: Option<&str>,
        batch_key: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        sim_doublet_ratio: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        expected_doublet_rate: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        stdev_doublet_rate: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_prin_comps: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_neighbors: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        threshold: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        into: Option<(String, String)>,
    ) -> PyResult<Self> {
        let defaults = Scrublet::default();
        let float = |parameter: &str, value, default: f64| {
            chain::optional_float(py, "scrublet", parameter, value)
                .map(|value| value.unwrap_or(default))
        };
        let (score_into, predicted_into) =
            into.unwrap_or((defaults.score_into.clone(), defaults.predicted_into.clone()));
        let parameters = Scrublet {
            batch_key: batch_key.map(str::to_owned),
            sim_doublet_ratio: float(
                "sim_doublet_ratio",
                sim_doublet_ratio,
                defaults.sim_doublet_ratio,
            )?,
            expected_doublet_rate: float(
                "expected_doublet_rate",
                expected_doublet_rate,
                defaults.expected_doublet_rate,
            )?,
            stdev_doublet_rate: float(
                "stdev_doublet_rate",
                stdev_doublet_rate,
                defaults.stdev_doublet_rate,
            )?,
            n_prin_comps: chain::optional_integer(py, "scrublet", "n_prin_comps", n_prin_comps, 1)?
                .unwrap_or(defaults.n_prin_comps),
            n_neighbors: chain::optional_integer(py, "scrublet", "n_neighbors", n_neighbors, 1)?,
            threshold: chain::optional_float(py, "scrublet", "threshold", threshold)?,
            seed: chain::integer(py, "scrublet", "seed", seed, 0)?,
            score_into,
            predicted_into,
        };
        self.derive(py, self.plan.scrublet(layer, parameters))
    }

    /// Score each cell for a list of genes (scanpy's ``tl.score_genes``).
    ///
    /// Adds one cell column: the mean of the listed genes in the cell less the mean of
    /// reference genes of similar expression. As scanpy: the genes of ``gene_pool`` are cut
    /// into bins by their mean over the cells, and ``ctrl_size`` genes are drawn from each bin
    /// that holds a listed gene. One seed draws the genes scanpy's ``random_state`` draws.
    /// Use a normalised, log-transformed layer. The layer is read twice, a block at a time.
    ///
    /// Parameters
    /// ----------
    /// gene_list : list of str
    ///     The genes scored: feature IDs, or symbols with ``by="symbol"``. Those the plan does
    ///     not have are ignored, with a ``UserWarning``; those an earlier filter on data drops
    ///     are left out when the plan runs.
    /// by : {"id", "symbol"}, default="id"
    ///     Whether ``gene_list`` and ``gene_pool`` hold feature IDs or symbols.
    /// layer : str or None, default=None
    ///     The layer scored; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// into : str, default="score"
    ///     The cell column written (scanpy's ``score_name``).
    /// ctrl_as_ref : bool, default=True
    ///     Whether listed genes count among the genes drawn from a bin, and are taken out
    ///     after the draw, as in scanpy 1; ``False`` takes them out before it.
    /// ctrl_size : int, default=50
    ///     Reference genes drawn from each bin.
    /// gene_pool : list of str or None, default=None
    ///     The genes the reference genes are drawn from, listed genes included; ``None`` for
    ///     every feature.
    /// n_bins : int, default=25
    ///     Bins of mean expression.
    /// seed : int
    ///     Seed of the draws (R7, R11), up to 4294967295; scanpy's default is 0.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: no listed gene is a feature of the plan, ``gene_pool`` lacks one, an
    ///     argument is out of range or ``into`` is not a valid column name. When the plan
    ///     runs: a value of the layer is not finite, there are too few genes for the bins, or
    ///     no reference gene is left.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// ResolutionError
    ///     ``CP-E204``: a symbol of several features. ``CP-E210``: symbols on a store
    ///     without them. ``CP-E214``: ``by`` is not ``"id"`` or ``"symbol"``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(1e4, layer="counts").log1p()
    /// >>> scored = atlas.score_genes(["CD3E"], by="symbol", n_bins=2, into="t_cell", seed=0)
    /// >>> print(str(scored).splitlines()[0])
    /// SCORE_GENES "log1p" -> "t_cell" gene_list=['ENSG01'] ctrl_as_ref=true ctrl_size=50 n_bins=2 seed=0
    /// >>> scored.pull("t_cell").dtype
    /// Float64
    #[pyo3(signature = (
        gene_list,
        /,
        *,
        by = "id",
        layer = None,
        into = "score",
        ctrl_as_ref = true,
        ctrl_size = None,
        gene_pool = None,
        n_bins = None,
        seed
    ))]
    #[allow(clippy::too_many_arguments)]
    fn score_genes(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        gene_list: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"id\", \"symbol\"]", imports = ("typing",)))]
        by: &str,
        layer: Option<&str>,
        into: &str,
        ctrl_as_ref: bool,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        ctrl_size: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str] | None", imports = ("collections.abc",)))]
        gene_pool: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] n_bins: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<Self> {
        const METHOD: &str = "score_genes";
        let by_symbol = by_symbol(py, METHOD, by)?;
        let named = |parameter: &str, value: &Bound<'_, PyAny>| {
            let names = chain::strings(py, METHOD, parameter, value)?;
            self.plan
                .features_named(METHOD, &names, by_symbol)
                .map_err(|error| to_py_err(py, &error))
        };
        let (genes, missing) = named("gene_list", gene_list)?;
        let pool = gene_pool
            .map(|pool| named("gene_pool", pool))
            .transpose()?
            .map(|(pool, _)| pool.into());
        let defaults = ScoreGenes::new(genes);
        let params = ScoreGenes {
            gene_pool: pool,
            ctrl_as_ref,
            ctrl_size: chain::optional_integer(py, METHOD, "ctrl_size", ctrl_size, 1)?
                .unwrap_or(defaults.ctrl_size),
            n_bins: chain::optional_integer(py, METHOD, "n_bins", n_bins, 2)?
                .unwrap_or(defaults.n_bins),
            seed: chain::integer(py, METHOD, "seed", seed, 0)?,
            into: into.to_owned(),
            ..defaults
        };
        let scored = self.derive(py, self.plan.score_genes(layer, params))?;
        gene_network::warn_ignored(py, METHOD, &missing)?;
        Ok(scored)
    }

    /// Score each cell for the S and G2/M phases of the cell cycle and name its phase
    /// (scanpy's ``tl.score_genes_cell_cycle``).
    ///
    /// Adds three cell columns: the two scores (``Float64``) and the phase (``Enum`` of
    /// ``"G1"``, ``"S"`` and ``"G2M"``), called ``"S_score"``, ``"G2M_score"`` and ``"phase"``
    /// unless ``into`` names them. Each score is that of ``score_genes`` with a ``ctrl_size`` of
    /// the length of the shorter list, and both start from the same seed, as in scanpy. The
    /// phase is that of the higher score, ``"S"`` if they are equal, and ``"G1"`` where both
    /// are below 0. Use a normalised, log-transformed layer. The layer is read twice, a block
    /// at a time.
    ///
    /// Parameters
    /// ----------
    /// s_genes : list of str
    ///     Genes of S phase: feature IDs, or symbols with ``by="symbol"``. Those the plan does
    ///     not have are ignored, with a ``UserWarning``, but count in the length of the list,
    ///     as in scanpy.
    /// g2m_genes : list of str
    ///     Genes of G2/M phase, in the same way.
    /// by : {"id", "symbol"}, default="id"
    ///     Whether the lists and ``gene_pool`` hold feature IDs or symbols.
    /// layer : str or None, default=None
    ///     The layer scored; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// ctrl_as_ref : bool, default=True
    ///     Whether listed genes count among the genes drawn from a bin, as in ``score_genes``.
    /// gene_pool : list of str or None, default=None
    ///     The genes the reference genes are drawn from, the genes of both lists included;
    ///     ``None`` for every feature.
    /// n_bins : int, default=25
    ///     Bins of mean expression.
    /// seed : int
    ///     Seed of the draws (R7, R11), up to 4294967295; scanpy's default is 0.
    /// into : tuple of (str, str, str) or None, default=None
    ///     Names of the S score, G2/M score and phase columns.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: no gene of a list is a feature of the plan, ``gene_pool`` lacks one, an
    ///     argument is out of range or a name of ``into`` is not valid or is given twice. When
    ///     the plan runs: a value of the layer is not finite, there are too few genes for the
    ///     bins, or no reference gene is left.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// ResolutionError
    ///     ``CP-E204``: a symbol of several features. ``CP-E210``: symbols on a store
    ///     without them. ``CP-E214``: ``by`` is not ``"id"`` or ``"symbol"``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(1e4, layer="counts").log1p()
    /// >>> scored = atlas.score_genes_cell_cycle(
    /// ...     s_genes=["ENSG01"], g2m_genes=["ENSG02"], n_bins=3, ctrl_as_ref=False, seed=0
    /// ... )
    /// >>> print(str(scored).splitlines()[0])
    /// SCORE_GENES_CELL_CYCLE "log1p" -> "S_score", "G2M_score", "phase" s_genes=['ENSG01'] g2m_genes=['ENSG02'] ctrl_as_ref=false ctrl_size=1 n_bins=3 seed=0
    /// >>> scored.pull("phase").to_list()
    /// ['S', 'G2M']
    #[pyo3(signature = (
        *,
        s_genes,
        g2m_genes,
        by = "id",
        layer = None,
        ctrl_as_ref = true,
        gene_pool = None,
        n_bins = None,
        seed,
        into = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn score_genes_cell_cycle(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        s_genes: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        g2m_genes: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"id\", \"symbol\"]", imports = ("typing",)))]
        by: &str,
        layer: Option<&str>,
        ctrl_as_ref: bool,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str] | None", imports = ("collections.abc",)))]
        gene_pool: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] n_bins: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        into: Option<(String, String, String)>,
    ) -> PyResult<Self> {
        const METHOD: &str = "score_genes_cell_cycle";
        let by_symbol = by_symbol(py, METHOD, by)?;
        // The IDs, the names without a feature and how many names were given.
        let named = |parameter: &str, value: &Bound<'_, PyAny>| {
            let names = chain::strings(py, METHOD, parameter, value)?;
            self.plan
                .features_named(METHOD, &names, by_symbol)
                .map(|(ids, missing)| (ids, missing, names.len() as u64))
                .map_err(|error| to_py_err(py, &error))
        };
        let (s_ids, mut missing, n_s) = named("s_genes", s_genes)?;
        let (g2m_ids, g2m_missing, n_g2m) = named("g2m_genes", g2m_genes)?;
        missing.extend(g2m_missing);
        let gene_pool = gene_pool
            .map(|pool| named("gene_pool", pool))
            .transpose()?
            .map(|(pool, ..)| pool.into());
        let (into, g2m_into, phase_into) = into.unwrap_or_else(|| {
            let [s, g2m, phase] = ["S_score", "G2M_score", "phase"].map(str::to_owned);
            (s, g2m, phase)
        });
        let defaults = ScoreGenes::new(s_ids);
        let params = ScoreGenes {
            gene_pool,
            ctrl_as_ref,
            // An empty list is refused by its own name.
            ctrl_size: n_s.min(n_g2m).max(1),
            n_bins: chain::optional_integer(py, METHOD, "n_bins", n_bins, 2)?
                .unwrap_or(defaults.n_bins),
            seed: chain::integer(py, METHOD, "seed", seed, 0)?,
            into,
            cell_cycle: Some(CellCycle {
                g2m_genes: g2m_ids.into(),
                g2m_into,
                phase_into,
            }),
            ..defaults
        };
        let scored = self.derive(py, self.plan.score_genes(layer, params))?;
        gene_network::warn_ignored(py, METHOD, &missing)?;
        Ok(scored)
    }

    /// Score each cell for every gene set of a network (decoupler's ``mt.ulm`` and
    /// ``mt.aucell``).
    ///
    /// Adds one ``Float64`` cell column per set, named ``<into>_<source>``: the activity of
    /// a transcription factor (CollecTRI), a pathway (PROGENy) or any gene set (MSigDB) in
    /// each cell. Give the network as decoupler does, such as
    /// ``pl.from_pandas(decoupler.op.collectri())``. The sets are scored one cell at a time
    /// over the features some cell has a value for. The layer is read twice, a block at a
    /// time.
    ///
    /// Parameters
    /// ----------
    /// network : polars.DataFrame
    ///     One row per set and target: ``source`` (the set), ``target`` (the feature) and,
    ///     optionally, ``weight`` (1 without it). Other columns and targets the plan does not
    ///     have are ignored.
    /// by : {"id", "symbol"}, default="id"
    ///     Whether ``target`` holds feature IDs or symbols.
    /// method : {"ulm", "aucell"}, default="ulm"
    ///     ``"ulm"``: the t-value of the slope of the cell's values on the set's weights (0
    ///     for a feature that is no target), positive for an active set. ``"aucell"``: how
    ///     early the targets come among the cell's features, highest value first, from 0 to 1;
    ///     it ignores ``weight``.
    /// layer : str or None, default=None
    ///     The layer scored; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer. Use a
    ///     log-transformed layer for ``"ulm"``.
    /// into : str or None, default=None
    ///     The start of the columns' names; ``None`` for the method's name (``ulm_STAT1``).
    /// min_targets : int, default=5
    ///     The least targets of a set (decoupler's ``tmin``). A set with fewer among the
    ///     plan's features gets no column. One that falls short only when the plan runs
    ///     (an earlier filter on data drops its targets, or no cell has them) is null.
    /// n_up : int or None, default=None
    ///     For ``"aucell"``: the features from the top that count; ``None`` for 5% of them.
    /// seed : int, default=0
    ///     For ``"aucell"``: seed of the order in which features of equal value are ranked
    ///     (R7, R11). 0 gives decoupler's order.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. The network is copied into the plan once, so
    ///     the plan JSON and a store's provenance hold it whole. Nothing is read from the
    ///     store. A cell without values is null in every column.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``network`` is not a ``polars.DataFrame``.
    /// PlanError
    ///     ``CP-E215``: ``network`` lacks a column, holds a null, a weight that is not
    ///     finite, a pair twice or a symbol of several features, or no set has
    ///     ``min_targets`` targets; an argument is out of range, or a column name is not valid
    ///     (a set's name with a ``:``). When the plan runs: a value of the layer is not
    ///     finite, or ``n_up`` is more than the features.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// ResolutionError
    ///     ``CP-E210``: symbols on a store without them. ``CP-E214``: ``by`` or ``method``
    ///     is none of the values above.
    ///
    /// Examples
    /// --------
    /// >>> import polars as pl
    /// >>> network = pl.DataFrame({
    /// ...     "source": ["TF1", "TF1", "TF2"],
    /// ...     "target": ["ENSG01", "ENSG03", "ENSG03"],
    /// ...     "weight": [1.0, -1.0, 1.0],
    /// ... })
    /// >>> atlas = scan(store).score_gene_sets(network, layer="counts", min_targets=1)
    /// >>> print(str(atlas).splitlines()[0])
    /// SCORE_GENE_SETS "counts" -> "ulm_*" sets=['TF1', 'TF2'] targets=3 method=ulm min_targets=1
    /// >>> atlas.select("ulm_TF1", "ulm_TF2").columns
    /// ['cell_id', 'ulm_TF1', 'ulm_TF2']
    #[pyo3(signature = (
        network,
        /,
        *,
        by = "id",
        method = "ulm",
        layer = None,
        into = None,
        min_targets = None,
        n_up = None,
        seed = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn score_gene_sets(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
        network: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"id\", \"symbol\"]", imports = ("typing",)))]
        by: &str,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"ulm\", \"aucell\"]", imports = ("typing",)))]
        method: &str,
        layer: Option<&str>,
        into: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        min_targets: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] n_up: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] seed: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Self> {
        const METHOD: &str = "score_gene_sets";
        let by_symbol = by_symbol(py, METHOD, by)?;
        let n_up = chain::optional_integer(py, METHOD, "n_up", n_up, 2)?;
        let seed = chain::optional_integer(py, METHOD, "seed", seed, 0)?.unwrap_or(0);
        let scoring =
            chain::gene_set_method(method, n_up, seed).map_err(|error| to_py_err(py, &error))?;
        let min_targets =
            chain::optional_integer(py, METHOD, "min_targets", min_targets, 1)?.unwrap_or(5);
        let rows = gene_network::rows(py, network)?;
        let plan = self
            .plan
            .gene_sets(METHOD, &rows, by_symbol, min_targets)
            .and_then(|sets| {
                let params = ScoreGeneSets {
                    sets: sets.into(),
                    method: scoring,
                    min_targets,
                    into: into.unwrap_or(method).to_owned(),
                };
                self.plan.score_gene_sets(layer, params)
            });
        self.derive(py, plan)
    }

    /// Label each cell with a pretrained CellTypist model (celltypist's ``annotate``).
    ///
    /// Adds cell columns: ``predicted_labels``, the cell type of the highest score;
    /// ``conf_score``, its probability; and, with ``clusters``, ``majority_voting``, the most
    /// frequent label in the cell's cluster. The scores are celltypist's, over the genes the
    /// model and the plan share. The layer is read a block at a time, once more with
    /// ``clusters``.
    ///
    /// The model file is a Python pickle, which could run code when Python loads it. cytoplex
    /// does not unpickle it: it reads the numbers and names itself, and refuses a file that
    /// holds anything a CellTypist model does not need.
    ///
    /// Parameters
    /// ----------
    /// model : str or os.PathLike
    ///     The path of a CellTypist model (``.pkl``), one of the published ones or written by
    ///     celltypist's ``Model.write``. celltypist keeps those it downloads in
    ///     ``~/.celltypist/data/models``; ``https://www.celltypist.org/models`` lists them.
    /// by : {"id", "symbol"}, default="id"
    ///     Whether the model's genes are feature IDs or symbols of the plan. The published
    ///     models have symbols. Of features with one symbol, the first one left counts.
    /// layer : str or None, default=None
    ///     The layer the model is applied to: ``log1p`` of counts normalized to 10,000 per
    ///     cell, over all genes. ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// clusters : str or None, default=None
    ///     A cell column of clusters that vote on one label each (celltypist's
    ///     ``over_clustering``); ``None`` for no vote. Small clusters work best: celltypist
    ///     runs Leiden with a resolution of 5 for less than 5,000 cells and up to 30 for
    ///     200,000 or more.
    /// min_proportion : float, default=0.0
    ///     The least fraction of a cluster's cells its label needs (celltypist's
    ///     ``min_prop``); a cluster below it is ``"Heterogeneous"``.
    /// min_probability : float or None, default=None
    ///     ``None`` gives each cell one type. A number gives it every type of a higher
    ///     probability, joined with ``|``, or ``"Unassigned"`` (celltypist's
    ///     ``mode="prob match"`` with this ``p_thres``, 0.5 there).
    /// scores : {"probability", "decision"} or None, default=None
    ///     Add a column per cell type with its probability, or with the decision score the
    ///     probability is the sigmoid of. ``None`` for neither. An ``.h5ad`` file cannot hold
    ///     those whose cell type has a ``/`` in its name (``CP-E124``), a store can.
    /// prefix : str, default=""
    ///     The start of every column's name.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. The model is read and copied into the plan once,
    ///     without the genes the plan does not have, so the plan JSON and a store's
    ///     provenance hold its numbers. Nothing is read from the store.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``model`` cannot be read, is no CellTypist model or shares no gene with
    ///     the plan; an argument is out of range; or a column name is not valid. When the plan
    ///     runs: a value of the layer is below 0 or above 9.22 (not such a ``log1p``), or a
    ///     cell has no cluster.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// ResolutionError
    ///     ``CP-E210``: symbols on a store without them, or ``clusters`` is not a cell column.
    ///     ``CP-E214``: ``by`` or ``scores`` is none of the values above.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(1e4, layer="counts").log1p()
    /// >>> labelled = atlas.annotate_cell_types(model)
    /// >>> print(str(labelled).splitlines()[0])
    /// ANNOTATE_CELL_TYPES "log1p" -> "predicted_labels" model="model.pkl" cell_types=2 features=2/3
    /// >>> labelled.select("predicted_labels", "conf_score").columns
    /// ['cell_id', 'predicted_labels', 'conf_score']
    #[pyo3(signature = (
        model,
        /,
        *,
        by = "id",
        layer = None,
        clusters = None,
        min_proportion = None,
        min_probability = None,
        scores = None,
        prefix = ""
    ))]
    #[allow(clippy::too_many_arguments)]
    fn annotate_cell_types(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.str | os.PathLike[builtins.str]", imports = ("os",)))]
        model: PathBuf,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"id\", \"symbol\"]", imports = ("typing",)))]
        by: &str,
        layer: Option<&str>,
        clusters: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_proportion: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_probability: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"probability\", \"decision\"] | None", imports = ("typing",)))]
        scores: Option<&str>,
        prefix: &str,
    ) -> PyResult<Self> {
        const METHOD: &str = "annotate_cell_types";
        let by_symbol = by_symbol(py, METHOD, by)?;
        let min_proportion =
            chain::optional_float(py, METHOD, "min_proportion", min_proportion)?.unwrap_or(0.0);
        let min_probability =
            chain::optional_float(py, METHOD, "min_probability", min_probability)?;
        let plan = py.detach(|| {
            let scores = scores.map(chain::cell_type_scores).transpose()?;
            let read = CellTypistModel::read(METHOD, "model", &model)?;
            let named = CellTypeModel {
                name: model
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                cell_types: read.cell_types,
                n_features: read.features.len() as u64,
                features: read.features,
                same_symbol: std::collections::BTreeMap::new(),
                means: read.means,
                scales: read.scales,
                coefficients: read.coefficients,
                intercepts: read.intercepts,
            };
            let params = AnnotateCellTypes {
                clusters: clusters.map(str::to_owned),
                min_proportion,
                min_probability,
                scores,
                prefix: prefix.to_owned(),
                ..AnnotateCellTypes::new(Arc::new(self.plan.cell_type_model(named, by_symbol)?))
            };
            self.plan.annotate_cell_types(layer, params)
        });
        self.derive(py, plan)
    }

    /// Take over a label from the nearest cells of an annotated reference store (scanpy's
    /// ``tl.ingest``).
    ///
    /// Projects each cell into the reference's PCA with its stored loadings, finds the
    /// ``n_neighbors`` reference cells nearest to it, and gives it their most frequent label;
    /// of equally frequent ones, the first category. Adds two cell columns and a cell embedding:
    ///
    /// - ``<label>`` (or ``into``): the label, categorical with all the reference's categories;
    /// - ``<label>_confidence``: the share of the neighbours that have it, from 0 to 1. A
    ///   reference cell without a label counts as a neighbour but gives no vote; a cell whose
    ///   neighbours all have none gets no label and a confidence of 0;
    /// - ``embedding`` (or ``embedding_into``): the cell's coordinates in the reference's PCA.
    ///
    /// The new cells must be normalized as the reference was, over all their genes. If the
    /// reference's PCA was computed on a ``scale``, pass the layer before scaling: the
    /// reference's own means and deviations are applied. Features are matched by ID. Those only
    /// the new cells have are not used, as the reference's PCA does not know them. Those only
    /// the reference has count as their mean in the reference, with a warning when the plan
    /// runs, and fewer than ``min_overlap`` of them is an error.
    ///
    /// The reference is named by its path. The plan records it with what it was built on, and
    /// refuses to run if the store has changed. Its embedding is held in memory; its layer is
    /// read one cell block, to check that it reproduces the embedding, or once through if it
    /// was scaled or features are missing. The new cells are streamed.
    ///
    /// Parameters
    /// ----------
    /// reference : str or os.PathLike
    ///     The path of a cytoplex store with the label, a PCA with its loadings, and the layer
    ///     the PCA (or its ``scale``) was computed on.
    /// label : str
    ///     The reference's cell column to take over: text or categorical.
    /// layer : str or None, default=None
    ///     The layer of this atlas to project, normalized as the reference's. ``None`` for the
    ///     layer the latest ``normalize_total``, ``log1p`` or ``scale`` of the plan wrote,
    ///     else the default layer.
    /// embedding : str, default="X_pca"
    ///     The reference's PCA.
    /// reference_layer : str or None, default=None
    ///     The reference's layer its PCA was computed on. Only a store that does not record it
    ///     needs it: for an imported ``.h5ad``, ``None`` takes the layer named as ``layer``, or
    ///     the only one. If the layer came from an earlier store that is gone, name it only if
    ///     it was not scaled.
    /// n_neighbors : int, default=15
    ///     How many reference cells vote.
    /// n_components : int or None, default=None
    ///     How many leading components the search uses; ``None`` for all. The embedding always
    ///     has all.
    /// metric : {"euclidean", "cosine"}, default="euclidean"
    ///     The distance. The search is exact.
    /// min_overlap : float, default=0.8
    ///     The least share of the features the reference's PCA uses that this atlas must have.
    /// into : str or None, default=None
    ///     The name of the label's column; its confidence is ``<into>_confidence``. ``None``
    ///     for the reference's name.
    /// embedding_into : str or None, default=None
    ///     The name of the embedding; ``None`` for the reference's name.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Of the reference, only its tables and loadings
    ///     are read now.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E224``: too few of the reference's features. ``CP-E225``: new cells cannot be
    ///     projected into the reference (it lacks the loadings or the layer, or the embedding
    ///     is not a PCA of it), or, when the plan runs, they are normalized differently.
    ///     ``CP-E215``: an argument is out of range, ``layer`` was scaled or fitted to this
    ///     atlas's cells, or it already has the embedding. ``CP-E220``: it already has the
    ///     label or confidence column.
    /// MissingMemberError
    ///     ``CP-E109``: no such ``layer``, or no such label, embedding or layer in the
    ///     reference.
    /// CorruptStoreError
    ///     ``CP-E127``: when the plan runs, the reference is not the store it was built on.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).normalize_total(1e4, layer="counts").log1p()
    /// >>> labelled = atlas.transfer_labels(reference, "cell_type", n_neighbors=2)
    /// >>> labelled.select("cell_type", "cell_type_confidence").columns
    /// ['cell_id', 'cell_type', 'cell_type_confidence']
    /// >>> "X_pca" in labelled.embeddings
    /// True
    #[pyo3(signature = (
        reference,
        label,
        /,
        *,
        layer = None,
        embedding = "X_pca",
        reference_layer = None,
        n_neighbors = None,
        n_components = None,
        metric = "euclidean",
        min_overlap = None,
        into = None,
        embedding_into = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn transfer_labels(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.str | os.PathLike[builtins.str]", imports = ("os",)))]
        reference: PathBuf,
        label: &str,
        layer: Option<&str>,
        embedding: &str,
        reference_layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_neighbors: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_components: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"euclidean\", \"cosine\"]", imports = ("typing",)))]
        metric: &str,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_overlap: Option<&Bound<'_, PyAny>>,
        into: Option<&str>,
        embedding_into: Option<&str>,
    ) -> PyResult<Self> {
        const METHOD: &str = "transfer_labels";
        let n_neighbors =
            chain::optional_integer(py, METHOD, "n_neighbors", n_neighbors, 1)?.unwrap_or(15);
        let n_components = chain::optional_integer(py, METHOD, "n_components", n_components, 1)?;
        let min_overlap =
            chain::optional_float(py, METHOD, "min_overlap", min_overlap)?.unwrap_or(0.8);
        let metric = chain::metric(METHOD, metric).map_err(|error| to_py_err(py, &error))?;
        let plan = py.detach(|| {
            let layer = self.plan.input_layer(METHOD, layer)?;
            cytoplex_exec::check_layer_of_new_cells(&self.plan, &layer)?;
            let found = cytoplex_exec::label_reference(
                &reference,
                label,
                embedding,
                reference_layer,
                Some(&layer),
            )?;
            let (into, embedding_into) =
                self.plan.transferred_names(&found, into, embedding_into)?;
            let params = TransferLabels {
                n_neighbors,
                n_components,
                metric,
                min_overlap,
                into,
                embedding_into,
                ..TransferLabels::new(Arc::new(found))
            };
            self.plan.transfer_labels(Some(&layer), params)
        });
        self.derive(py, plan)
    }

    /// The ambient RNA profile of a raw (unfiltered) matrix: what its empty droplets hold.
    ///
    /// Run it on a scan of the raw matrix, the one with every barcode, and give the result
    /// to ``remove_ambient`` on the cells of the same sample. A droplet counts as empty if
    /// it has at least one count and fewer than ``max_counts`` (SoupX's
    /// ``estimateSoup(soupRange = c(0, 100))``). Runs the plan now, reading only ``layer``
    /// (R1), a block at a time; nothing is written.
    ///
    /// Parameters
    /// ----------
    /// layer : str or None, default=None
    ///     The layer of raw counts; ``None`` for the plan's default layer.
    /// max_counts : float, default=100
    ///     A droplet with this many counts or more is not empty.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan runs.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame the caller owns (R2), one row per feature in the plan's order:
    ///     ``feature_id`` (``String``), ``counts`` (``Float64``, over the empty droplets)
    ///     and ``fraction`` (``Float64``, of all those counts; it adds up to 1).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: no droplet is empty (a filtered matrix, or a ``max_counts`` that is
    ///     too low), the layer holds a value that is negative, NaN or infinite, or an argument
    ///     that is not accepted.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None`` and the plan has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).ambient_profile(layer="counts").columns
    /// ['feature_id', 'counts', 'fraction']
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    #[pyo3(signature = (*, layer = None, max_counts = None, memory_limit = None, threads = None, progress = None))]
    fn ambient_profile<'py>(
        &self,
        py: Python<'py>,
        layer: Option<String>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        max_counts: Option<&Bound<'py, PyAny>>,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let function = "Atlas.ambient_profile";
        let max_counts =
            chain::optional_float(py, function, "max_counts", max_counts)?.unwrap_or(100.0);
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        data_access::ambient_profile(py, function, &self.plan, layer, max_counts, args)
    }

    /// The background of each protein for ``normalize_dsb``: its level in the empty droplets
    /// of a raw (unfiltered) matrix.
    ///
    /// Run it on a scan of the raw matrix, the one with every barcode, and give it the cells
    /// of the same sample. A droplet counts as empty if it is none of ``cells`` and has
    /// ``min_counts`` counts or more and fewer than ``max_counts``, over the proteins of
    /// ``cells``. The defaults are the range of the ``dsb`` package's guide; look at the
    /// totals of the raw matrix, as the best range depends on how deep the proteins were
    /// sequenced. The guide also leaves out droplets with more than about 300 RNA counts:
    /// filter the raw plan first to do that. Runs the plan now, reading only ``layer`` (R1),
    /// a block at a time; nothing is written.
    ///
    /// Parameters
    /// ----------
    /// cells : Atlas or None
    ///     The proteins of the cells, the atlas ``normalize_dsb`` will run on. Its cells are
    ///     left out by ``cell_id``, and only its features are read. ``None`` if no droplet of
    ///     this plan holds a cell and it has the proteins alone.
    /// layer : str or None, default=None
    ///     The layer of raw counts; ``None`` for the layer the latest step of the plan wrote,
    ///     else the default layer.
    /// min_counts : float, default=32
    ///     A droplet with fewer counts is left out.
    /// max_counts : float, default=1000
    ///     A droplet with this many counts or more is not empty.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan runs.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame the caller owns (R2), one row per protein: ``feature_id``
    ///     (``String``), ``mean`` and ``std`` (``Float64``, of ``log(counts + 10)`` over the
    ///     empty droplets, the ``std`` over ``n - 1``) and ``n_droplets`` (``UInt64``, how many
    ///     droplets these are, the same in every row).
    ///
    /// Warns
    /// -----
    /// UserWarning
    ///     Some of ``cells`` are not in the raw store by their ``cell_id``.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: fewer than 2 droplets are empty (a filtered matrix, or a range that
    ///     does not fit), a feature of ``cells`` is not in this plan, none of its cells is in
    ///     this store, the layer holds a negative value, NaN or infinity, or an argument
    ///     that is not accepted.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None`` and the plan has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).dsb_background(None, layer="counts", min_counts=0).columns
    /// ['feature_id', 'mean', 'std', 'n_droplets']
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    #[pyo3(signature = (cells, /, *, layer = None, min_counts = None, max_counts = None, memory_limit = None, threads = None, progress = None))]
    #[allow(clippy::too_many_arguments)] // the documented keyword arguments
    fn dsb_background<'py>(
        &self,
        py: Python<'py>,
        cells: Option<PyRef<'py, Self>>,
        layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        min_counts: Option<&Bound<'py, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        max_counts: Option<&Bound<'py, PyAny>>,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let function = "Atlas.dsb_background";
        let number = |name: &str, value, default| {
            chain::optional_float(py, function, name, value).map(|value| value.unwrap_or(default))
        };
        let range = dsb::EmptyRange {
            min_counts: number("min_counts", min_counts, 32.0)?,
            max_counts: number("max_counts", max_counts, 1000.0)?,
        };
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        let cells = cells.map(|cells| Arc::clone(&cells.plan));
        dsb::background(py, &self.plan, cells.as_ref(), layer, range, args)
    }

    /// Remove ambient RNA from the counts of each cell (SoupX's ``autoEstCont`` and
    /// ``adjustCounts``).
    ///
    /// Every droplet also holds RNA of broken cells, so a cell shows a little of the
    /// markers of the others. This takes the fraction ``contamination`` of each cluster's
    /// counts away, shared among the features as in the ``profile`` of the empty droplets
    /// and among the cells by their totals, never more than a count. Without
    /// ``contamination`` it is estimated, one for all cells, from marker features in the
    /// clusters that do not express them. Cluster the cells first (a rough clustering
    /// will do), and run this before features are filtered. The layer is read a block at a
    /// time, usually about 9 times.
    ///
    /// The estimate is too high for nearly clean samples, as SoupX's is: 0.08 for a true
    /// 0.02 in our tests, which made the counts worse. Pass ``contamination`` when you
    /// expect less than about 0.05.
    ///
    /// Parameters
    /// ----------
    /// profile : polars.DataFrame
    ///     What ``ambient_profile`` gives for the raw matrix of the same sample:
    ///     ``feature_id`` and ``counts``, with every feature of this plan. Other columns
    ///     and features are ignored.
    /// clusters : str
    ///     The cell column of the clusters, such as ``"leiden"``.
    /// contamination : float or None, default=None
    ///     The fraction of the counts that is ambient, from 0 to 1; ``None`` estimates it.
    /// layer : str or None, default=None
    ///     The layer of raw counts; ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer. After a
    ///     clustering, name the counts: ``layer="counts"``.
    /// into : str or None, default=None
    ///     The layer written (a new name, or an existing layer to replace); ``None`` for
    ///     ``"corrected"``. ``float32``, not rounded, with the counts that were all ambient
    ///     left out.
    /// contamination_into : str, default="contamination"
    ///     The ``Float64`` cell column written: the fraction used, the same in every cell.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. The profile is copied into the plan once, so
    ///     the plan JSON and a store's provenance hold it whole. Nothing is read from the
    ///     store.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``profile`` is not a ``polars.DataFrame``.
    /// PlanError
    ///     ``CP-E215``: ``profile`` lacks a column or a feature of the plan, or holds a
    ///     null, a feature twice or a count that is negative or not finite;
    ///     ``contamination`` is not from 0 to 1; a name is not valid. When the plan runs:
    ///     the layer does not hold counts, a cell has no cluster, there are more than 100
    ///     clusters, or the contamination cannot be estimated (no marker feature, or more
    ///     than half of the counts).
    ///     ``CP-E220``: ``into`` is ``None`` and the plan already has the layer
    ///     ``"corrected"``; pass ``into=`` to name the output.
    /// MissingMemberError
    ///     ``CP-E109``: ``layer`` is not a layer of the plan.
    /// ResolutionError
    ///     ``CP-E210``: no cell column ``clusters``. ``CP-E211``: ``layer`` is ``None``, no
    ///     step wrote a layer and the plan has no default layer.
    ///
    /// Examples
    /// --------
    /// >>> raw = scan(store).with_default_layer("counts")
    /// >>> atlas = raw.with_cells(cluster=cell_column("cell_id") == "AAAC-1")
    /// >>> atlas = atlas.remove_ambient(raw.ambient_profile(), clusters="cluster", contamination=0.1)
    /// >>> print(str(atlas).splitlines()[0])
    /// REMOVE_AMBIENT "counts" -> "corrected" clusters="cluster" contamination=0.1 -> "contamination" profile=3 features
    #[pyo3(signature = (profile, /, *, clusters, contamination = None, layer = None, into = None, contamination_into = "contamination"))]
    #[allow(clippy::too_many_arguments)]
    fn remove_ambient(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
        profile: &Bound<'_, PyAny>,
        clusters: &str,
        #[gen_stub(override_type(type_repr = "builtins.float | None", imports = ()))]
        contamination: Option<&Bound<'_, PyAny>>,
        layer: Option<&str>,
        into: Option<&str>,
        contamination_into: &str,
    ) -> PyResult<Self> {
        const METHOD: &str = "remove_ambient";
        let contamination = chain::optional_float(py, METHOD, "contamination", contamination)?;
        let (feature_ids, ambient_counts) = ambient_profile::columns(py, profile)?;
        let plan = self
            .plan
            .into_or_default(ChainStep::RemoveAmbient, into)
            .and_then(|into| {
                let params = AmbientRna {
                    feature_ids: feature_ids.into(),
                    ambient_counts: ambient_counts.into(),
                    clusters: clusters.to_owned(),
                    contamination,
                    contamination_into: contamination_into.to_owned(),
                };
                self.plan.remove_ambient(layer, &into, params)
            });
        self.derive(py, plan)
    }

    /// Rank the features of each group by a differential expression test (scanpy's
    /// ``rank_genes_groups`` then ``rank_genes_groups_df``).
    ///
    /// The arguments and the plan's layer and ``groupby`` column are checked now; the
    /// plan runs only when the returned frame is collected (R1), with the GIL released.
    /// One row per (group, feature): groups in order (an ``Enum`` column's categories,
    /// numbers by value, else text sorted; or as ``groups`` lists them), each group's
    /// features by statistic, descending (ties in feature order). Cells with a null label
    /// are in no group and in every rest.
    ///
    /// The defaults are those of scanpy 2 and closest to Seurat's. scanpy 1's are
    /// ``method="t-test", tie_correct=False, mean_in_log_space=True``.
    ///
    /// Parameters
    /// ----------
    /// groupby : str
    ///     The cell column whose values are the groups (stored, or added by
    ///     ``with_cells``).
    /// method : {"t-test", "wilcoxon"}, default="wilcoxon"
    ///     Wilcoxon's rank-sum test (normal approximation), or Welch's t-test.
    /// layer : str or None, default=None
    ///     The layer tested (log data, as scanpy expects); ``None`` for the layer the latest ``normalize_total``,
    ///     ``log1p`` or ``scale`` of the plan wrote, else the default layer.
    /// groups : list of str or None, default=None
    ///     The groups tested, in this order; ``None`` tests every group. The rest is
    ///     still every other cell.
    /// reference : str or None, default=None
    ///     The group every other is compared with; ``None`` compares with the rest.
    /// n_features : int or None, default=None
    ///     Keep the first this many features of each group; ``None`` keeps every feature.
    /// rankby_abs : bool, default=False
    ///     Order features by the absolute statistic.
    /// tie_correct : bool, default=True
    ///     Wilcoxon only (the t-test has no ranks and ignores it): correct the variance for
    ///     ties, as Seurat does. Most values of a gene are tied zeros, and without the
    ///     correction the p-values are too large.
    /// mean_in_log_space : bool, default=False
    ///     How the log fold change averages. ``False`` turns each value into expression
    ///     (``expm1``) and averages that, as Seurat does; ``True`` averages the log values,
    ///     then turns the averages into expression. It changes only ``log_fold_change``,
    ///     never the test.
    /// pts : bool, default=False
    ///     Add ``fraction_in_group`` and ``fraction_in_reference``: the share (0 to 1) of
    ///     cells whose value is not zero, in the group and in the ``reference`` (or the
    ///     rest).
    /// correction : {"benjamini-hochberg", "bonferroni"}, default="benjamini-hochberg"
    ///     How the p-values are adjusted.
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks, one cell block in flight per
    ///     thread (smaller blocks on more than 2, task 5.14); ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    ///
    /// Returns
    /// -------
    /// polars.LazyFrame
    ///     Columns ``group``, ``feature_id`` (``String``), ``statistic``,
    ///     ``log_fold_change``, ``p_value``, ``adjusted_p_value`` (``Float64``), and with
    ///     ``pts`` also ``fraction_in_group``, ``fraction_in_reference`` (``Float64``).
    ///     Collecting it runs the plan and returns a new frame the caller owns
    ///     (R2), handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an unknown ``method`` or ``correction``, ``n_features`` below 1,
    ///     ``threads`` below 1; when collected, an empty or repeated ``groups``, no
    ///     labelled cell, or a tested group of one cell.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan
    ///     has no default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer or ``groupby`` is not in the plan.
    /// ResolutionError
    ///     ``CP-E214`` (when collected): a ``groups`` or ``reference`` label no cell
    ///     has.
    ///
    /// Examples
    /// --------
    /// >>> frame = scan(store).rank_genes_groups("cell_id", layer="counts")
    /// >>> frame.collect_schema().names()
    /// ['group', 'feature_id', 'statistic', 'log_fold_change', 'p_value', 'adjusted_p_value']
    #[pyo3(signature = (
        groupby,
        /,
        *,
        method = "wilcoxon",
        layer = None,
        groups = None,
        reference = None,
        n_features = None,
        rankby_abs = false,
        tie_correct = true,
        mean_in_log_space = false,
        pts = false,
        correction = "benjamini-hochberg",
        threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    #[gen_stub(override_return_type(type_repr = "polars.LazyFrame", imports = ("polars",)))]
    fn rank_genes_groups<'py>(
        &self,
        py: Python<'py>,
        groupby: &str,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"t-test\", \"wilcoxon\"]", imports = ("typing",)))]
        method: &str,
        layer: Option<String>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str] | None", imports = ("collections.abc",)))]
        groups: Option<&Bound<'_, PyAny>>,
        reference: Option<String>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        n_features: Option<&Bound<'_, PyAny>>,
        rankby_abs: bool,
        tie_correct: bool,
        mean_in_log_space: bool,
        pts: bool,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"benjamini-hochberg\", \"bonferroni\"]", imports = ("typing",)))]
        correction: &str,
        threads: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let groups = groups
            .filter(|groups| !groups.is_none())
            .map(|groups| chain::strings(py, "rank_genes_groups", "groups", groups))
            .transpose()?;
        let n_features =
            chain::optional_integer(py, "rank_genes_groups", "n_features", n_features, 1)?
                .map(|value| usize::try_from(value).unwrap_or(usize::MAX))
                .and_then(NonZeroUsize::new);
        let parameters = (|| {
            let mut parameters = RankGenesGroups::new(groupby, chain::differential_test(method)?);
            parameters.layer = layer;
            parameters.groups = groups;
            parameters.reference = reference;
            parameters.n_features = n_features;
            parameters.rankby_abs = rankby_abs;
            parameters.tie_correct = tie_correct;
            parameters.mean_in_log_space = mean_in_log_space;
            parameters.pts = pts;
            parameters.correction = chain::correction(correction)?;
            rank_genes::check(&self.plan, &parameters)?;
            Ok::<_, CytoplexError>(parameters)
        })()
        .map_err(|error| to_py_err(py, &error))?;
        let threads = terminal::threads(py, "rank_genes_groups", threads)?;
        rank_genes::lazy_frame(
            py,
            Arc::clone(&self.plan),
            self.collected.clone(),
            parameters,
            threads,
        )
    }

    /// Measure how strongly groups of cells are connected in the neighbour graph: PAGA
    /// (scanpy's ``tl.paga``).
    ///
    /// Counts the edges between every two groups and divides them by the number expected
    /// if each cell's edges ended at random cells. The values are scanpy's (model v1.2)
    /// on the same graph and labels. The table is returned and not stored, as a store has
    /// no place for a groups by groups member. The arguments are checked now; the plan
    /// runs only when the returned frame is collected (R1), with the GIL released.
    /// Cells with a null label are left out with their edges, as if filtered away first.
    ///
    /// Parameters
    /// ----------
    /// by : str
    ///     The cell column whose values are the groups, such as ``"leiden"``.
    /// graph : str, default="distances"
    ///     The cell graph whose edges are counted; their weights are not used. scanpy
    ///     counts those of ``distances``, each cell's nearest neighbours; the
    ///     ``connectivities`` hold every edge in both directions and give other values.
    /// memory_limit : str or int or None, default=None
    ///     The most memory collecting the frame may add to the process, as
    ///     ``Atlas.collect`` takes it. The rows of the frame are not counted: they are few
    ///     unless ``by`` has nearly as many groups as cells.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    ///
    /// Returns
    /// -------
    /// polars.LazyFrame
    ///     One row for each two groups with an edge between them, each pair once, in the
    ///     groups' order (an ``Enum`` column's categories, numbers by value, else text
    ///     sorted): ``group`` and ``other_group`` (``String``), ``connectivity``
    ///     (``Float64``, above 0 and at most 1), ``n_edges`` (``UInt64``, in either
    ///     direction), ``expected_n_edges`` (``Float64``) and ``in_tree``
    ///     (``Boolean``: whether the pair is in the tree of the strongest connections,
    ///     scanpy's ``connectivities_tree``). Two groups without a row have
    ///     connectivity 0. Collecting it runs the plan and returns a new frame the
    ///     caller owns (R2).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit`` or ``threads`` that is not accepted; when
    ///     collected, no cell has a label.
    /// MissingMemberError
    ///     ``CP-E109``: ``by`` or ``graph`` is not in the plan.
    /// MemoryLimitError
    ///     ``CP-E401``: when collected, the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).pca(layer="counts", into="pca", n_components=1, seed=0)
    /// >>> frame = atlas.neighbors(n_neighbors=2).paga("cell_id")
    /// >>> frame.collect().rows()
    /// [('AAAC-1', 'AAAG-1', 1.0, 2, 2.0, True)]
    #[pyo3(signature = (by, /, *, graph = "distances", memory_limit = None, threads = None))]
    #[gen_stub(override_return_type(type_repr = "polars.LazyFrame", imports = ("polars",)))]
    fn paga<'py>(
        &self,
        py: Python<'py>,
        by: String,
        graph: &str,
        #[gen_stub(override_type(type_repr = "builtins.str | builtins.int | None", imports = ()))]
        memory_limit: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] threads: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        terminal::memory_limit(py, "paga", memory_limit)?;
        terminal::threads(py, "paga", threads)?;
        paga::lazy_frame(
            py,
            Arc::clone(&self.plan),
            self.collected.clone(),
            by,
            graph.to_owned(),
            memory_limit.map(|limit| limit.clone().unbind()),
            threads.map(|threads| threads.clone().unbind()),
        )
    }

    /// Test a condition across pseudobulk samples: DESeq2's negative-binomial Wald
    /// test, as PyDESeq2.
    ///
    /// Run on an atlas whose cells are pseudobulk samples: counts summed per sample
    /// and cell type by ``aggregate(["sample", "condition", "cell_type"],
    /// layer="counts")``, then one cell type and the groups with enough cells kept
    /// (``filter((cell_column("cell_type") == "B") & (cell_column("n_cells") >= 10))``).
    /// Each sample's ``condition`` and ``covariates`` are its labels (an aggregate's
    /// ``by`` columns). With ``filter_by_expression``, the features edgeR's
    /// ``filterByExpr`` drops (grouped by ``condition``) are left out first. The kept
    /// features are fitted as PyDESeq2 0.7's ``DeseqDataSet(design="~covariates +
    /// condition").deseq2()`` (median-of-ratios size factors, a parametric dispersion
    /// trend, MAP dispersions, Cook's outliers refitted in conditions with 7 or more
    /// samples) and tested as ``DeseqStats(contrast=[condition, test,
    /// reference]).summary()`` (the p-values of Cook's outliers dropped, independent
    /// filtering at ``alpha``, then Benjamini-Hochberg). Every covariate is categorical.
    /// A feature left with no count once its outliers are replaced has a p-value of 1, as in
    /// R's DESeq2, not null.
    /// The dispersion trend is fitted to the features R's DESeq2 takes.
    /// With 3 or fewer residual degrees of freedom (2 against 2 samples), the prior's
    /// variance is estimated as R's DESeq2 does.
    /// Log fold changes are not shrunk. The arguments and the plan's layer and columns are
    /// checked now; the plan runs only when the returned frame is collected (R1), with the
    /// GIL released. The fit holds the samples x kept features counts in ``float64``.
    ///
    /// Parameters
    /// ----------
    /// condition : str
    ///     The cell column holding each sample's condition.
    /// method : {"deseq2"}, default="deseq2"
    ///     The test: DESeq2's negative-binomial Wald test, as PyDESeq2 (the only
    ///     method for now).
    /// test : str
    ///     The condition tested (the fold change's numerator).
    /// reference : str
    ///     The condition it is compared with; every other condition still informs the
    ///     dispersions.
    /// covariates : sequence of str, default=()
    ///     Cell columns of further categorical factors in the design (a batch, a donor
    ///     in a paired design); each one's first level is its baseline.
    /// layer : str or None, default=None
    ///     The layer of counts (whole numbers): ``None`` for the layer the latest step
    ///     wrote, else the default layer (an aggregate's summed layer).
    /// filter_by_expression : bool, default=True
    ///     Keep only the features edgeR's ``filterByExpr`` keeps, with ``condition`` as
    ///     its group and the four settings below.
    /// min_count : float, default=10
    ///     The count a feature needs in a sample of median library size.
    /// min_total_count : float, default=15
    ///     The total count a feature needs over the samples.
    /// large_n : float, default=10
    ///     The group size beyond which only ``min_proportion`` of further samples count.
    /// min_proportion : float, default=0.7
    ///     The share of samples beyond ``large_n`` a feature must be expressed in.
    /// alpha : float, default=0.05
    ///     The significance level independent filtering optimises.
    /// threads : int or None, default=None
    ///     Threads that read the plan and fit the features; ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    ///
    /// Returns
    /// -------
    /// polars.LazyFrame
    ///     One row per feature tested, in feature order: ``feature_id`` (``String``),
    ///     ``base_mean``, ``log2_fold_change``, ``log2_fold_change_se``,
    ///     ``statistic``, ``p_value``, ``adjusted_p_value`` (``Float64``; null where
    ///     PyDESeq2 gives ``NaN``: a feature with no count, a Cook's outlier's p-value, a
    ///     feature independent filtering drops). Collecting it runs the plan and returns
    ///     a new frame the caller owns (R2), handed to Polars without a copy.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an unknown ``method``, ``test`` equals ``reference``, a covariate is repeated or is
    ///     ``condition``, ``alpha`` is outside (0, 1), a negative ``filter_by_expression``
    ///     setting or ``min_proportion`` outside [0, 1], ``threads`` below 1.
    ///     ``CP-E129`` (when collected): a sample with a null label, a count that is
    ///     negative or not whole, a design without full rank or without a replicate,
    ///     no feature kept, or every feature with a zero in some sample.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan has
    ///     no default layer. ``CP-E214`` (when collected): ``test`` or ``reference`` is
    ///     no sample's condition.
    /// MissingMemberError
    ///     ``CP-E109``: the layer, ``condition`` or a covariate is not in the plan.
    ///
    /// Examples
    /// --------
    /// >>> samples = scan(store).aggregate("cell_id", layer="counts")
    /// >>> frame = samples.differential_expression("cell_id", test="c2", reference="c1")
    /// >>> frame.collect_schema().names()
    /// ['feature_id', 'base_mean', 'log2_fold_change', 'log2_fold_change_se', 'statistic', 'p_value', 'adjusted_p_value']
    #[pyo3(signature = (
        condition,
        /,
        *,
        method = "deseq2",
        test,
        reference,
        covariates = chain::StringsArgument::EMPTY,
        layer = None,
        filter_by_expression = true,
        min_count = 10.0,
        min_total_count = 15.0,
        large_n = 10.0,
        min_proportion = 0.7,
        alpha = 0.05,
        threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    #[gen_stub(override_return_type(type_repr = "polars.LazyFrame", imports = ("polars",)))]
    fn differential_expression<'py>(
        &self,
        py: Python<'py>,
        condition: &str,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"deseq2\"]", imports = ("typing",)))]
        method: &str,
        test: &str,
        reference: &str,
        covariates: chain::StringsArgument,
        layer: Option<String>,
        filter_by_expression: bool,
        min_count: f64,
        min_total_count: f64,
        large_n: f64,
        min_proportion: f64,
        alpha: f64,
        threads: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        chain::differential_expression_method(method).map_err(|error| to_py_err(py, &error))?;
        let covariates = covariates.strings(py, "differential_expression", "covariates")?;
        let mut parameters = Deseq2::new(condition, test, reference);
        parameters.covariates = covariates;
        parameters.layer = layer;
        parameters.filter_by_expression = filter_by_expression.then_some(FilterByExpression {
            min_count,
            min_total_count,
            large_n,
            min_proportion,
        });
        parameters.alpha = alpha;
        parameters
            .check(&self.plan)
            .map_err(|error| to_py_err(py, &error))?;
        let threads = terminal::threads(py, "differential_expression", threads)?;
        deseq2::lazy_frame(
            py,
            Arc::clone(&self.plan),
            self.collected.clone(),
            parameters,
            threads,
        )
    }

    /// Test which features change along a numeric cell column, such as a pseudotime.
    ///
    /// Fits each feature with a smooth curve of the column (a natural cubic spline, R's
    /// ``splines::ns``) by least squares and compares it with a constant by an F-test, so it finds
    /// features that rise, fall, or peak on the way. ``correlation`` says which way a feature
    /// goes overall. The p-values are adjusted for the number of features
    /// (Benjamini-Hochberg).
    ///
    /// **The p-values are too small** when the column was computed from the same features, as
    /// ``dpt`` does: the cells were put in the order in which these features change, so some
    /// change along it even where there is no trajectory. The test also takes the cells as
    /// independent, which cells of one donor are not. Use the table to rank features, not as
    /// proof that one changes; with thousands of cells nearly every p-value is small, so look
    /// at ``statistic`` and ``correlation``. A feature seen in few cells (30 or fewer) can have a
    /// tiny p-value by chance: drop such features first.
    ///
    /// Cells whose value is null, ``NaN`` or infinite (``dpt`` gives infinity to cells that the
    /// root is not connected to) are left out, and so are cells without a value of a
    /// covariate. The arguments are checked now; the plan runs when the returned frame is
    /// collected (R1), with the GIL released: once for the cell columns, then once for the
    /// layer, streamed. A step that both need runs twice, such as a ``filter`` on a
    /// pseudotime computed in the plan: ``collect()`` first.
    ///
    /// Parameters
    /// ----------
    /// column : str
    ///     The numeric cell column, such as ``"dpt_pseudotime"``.
    /// method : {"spline"}, default="spline"
    ///     The test (the only method for now).
    /// layer : str or None, default=None
    ///     The layer tested (log-normalized data); ``None`` for the layer the latest
    ///     ``normalize_total``, ``log1p`` or ``scale`` of the plan wrote, else the default
    ///     layer.
    /// degrees_of_freedom : int, default=5
    ///     How flexible the curve is: 1 is a straight line, and more follow narrower peaks. The
    ///     column needs more distinct values than this.
    /// covariates : sequence of str, default=()
    ///     Cell columns of categorical factors (a batch, a donor) whose effect is taken out
    ///     first. ``correlation`` is then the partial correlation.
    /// memory_limit : str or int or None, default=None
    ///     The most memory collecting the frame may add to the process, as
    ///     ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    ///
    /// Returns
    /// -------
    /// polars.LazyFrame
    ///     One row per feature, in feature order: ``feature_id`` (``String``), ``correlation``
    ///     (with the column, from -1 to 1: above 0 for a feature that rises overall, near 0
    ///     for one that peaks midway), ``statistic`` (F), ``p_value`` and ``adjusted_p_value``
    ///     (all ``Float64``). A feature that does not vary has nulls and does not count in the
    ///     adjustment. Collecting it runs the plan and returns a new frame the caller owns
    ///     (R2), handed to Polars without a copy.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an unknown ``method``, ``degrees_of_freedom`` below 1, a ``column`` that
    ///     is not numeric, a covariate of floats, a column named twice, or a ``memory_limit``
    ///     or ``threads`` that is not accepted; when collected, a layer value that is not
    ///     finite. ``CP-E137`` (when collected): no cell with a value, a constant column, fewer
    ///     distinct values or cells than the curve needs, covariates that determine the
    ///     column, or more than 1,000 combinations of their values.
    /// ResolutionError
    ///     ``CP-E211``: ``layer`` is ``None``, no step wrote a layer and the plan has no
    ///     default layer.
    /// MissingMemberError
    ///     ``CP-E109``: the layer or a column is not in the plan.
    /// MemoryLimitError
    ///     ``CP-E401``: when collected, the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_cells(time=total_counts(layer="counts"))
    /// >>> frame = atlas.differential_expression_along("time", layer="counts")
    /// >>> frame.collect_schema().names()
    /// ['feature_id', 'correlation', 'statistic', 'p_value', 'adjusted_p_value']
    #[pyo3(signature = (
        column,
        /,
        *,
        method = "spline",
        layer = None,
        degrees_of_freedom = None,
        covariates = chain::StringsArgument::EMPTY,
        memory_limit = None,
        threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    #[gen_stub(override_return_type(type_repr = "polars.LazyFrame", imports = ("polars",)))]
    fn differential_expression_along<'py>(
        &self,
        py: Python<'py>,
        column: String,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"spline\"]", imports = ("typing",)))]
        method: &str,
        layer: Option<String>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        degrees_of_freedom: Option<&Bound<'_, PyAny>>,
        covariates: chain::StringsArgument,
        #[gen_stub(override_type(type_repr = "builtins.str | builtins.int | None", imports = ()))]
        memory_limit: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] threads: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        const FUNCTION: &str = "differential_expression_along";
        chain::differential_expression_along_method(method)
            .map_err(|error| to_py_err(py, &error))?;
        let degrees_of_freedom =
            chain::optional_integer(py, FUNCTION, "degrees_of_freedom", degrees_of_freedom, 1)?;
        let parameters = ExpressionTrend {
            column,
            layer,
            degrees_of_freedom: degrees_of_freedom
                .map_or(5, |value| usize::try_from(value).unwrap_or(usize::MAX)),
            covariates: covariates.strings(py, FUNCTION, "covariates")?,
        };
        differential_expression_along::lazy_frame(
            py,
            Arc::clone(&self.plan),
            self.collected.clone(),
            parameters,
            terminal::memory_limit(py, FUNCTION, memory_limit)?,
            terminal::threads(py, FUNCTION, threads)?,
        )
    }

    /// Test whether the share of the cells that each group takes differs between conditions:
    /// ``propeller`` of the R package speckle.
    ///
    /// Counts the cells of each group (a cell type, a cluster) in each sample and tests the
    /// shares, with the samples as the replicates: cells of one sample are not independent, so
    /// testing the cells themselves finds differences that are not there. The shares are
    /// transformed, each group is fitted with a linear model of ``condition`` and
    /// ``covariates``, and its variance is moderated by those of the other groups, as limma's
    /// ``eBayes`` does. With ``test`` and ``reference``, a t-test compares these two
    /// conditions; without them, an F-test asks whether any conditions differ. The p-values are
    /// adjusted for the number of groups (Benjamini-Hochberg).
    ///
    /// The shares of a sample add up to 1, so when one group grows the others shrink: a small
    /// change beside a large one may be only its counterpart.
    ///
    /// A cell whose ``groupby`` or ``sample`` is null is left out, as if filtered away first. A
    /// group that a sample lacks has a share of 0 there. The arguments are checked now; the
    /// plan runs, for these columns only, when the returned frame is collected (R1), with the
    /// GIL released.
    ///
    /// Parameters
    /// ----------
    /// condition : str
    ///     The cell column holding the condition of each cell's sample.
    /// method : {"propeller"}, default="propeller"
    ///     The test (the only method for now).
    /// groupby : str
    ///     The cell column whose values are the groups, such as ``"cell_type"``.
    /// sample : str
    ///     The cell column naming each cell's sample. A sample has one condition: a donor seen
    ///     in two conditions is two samples, with the donor as a covariate.
    /// test : str or None, default=None
    ///     The condition tested; ``None`` for this and ``reference`` compares all conditions.
    /// reference : str or None, default=None
    ///     The condition it is compared with. The samples of every other condition still inform
    ///     the variances.
    /// covariates : sequence of str, default=()
    ///     Cell columns of further categorical factors in the model (a batch, the donor in a
    ///     paired design), with one value per sample.
    /// transform : {"logit", "arcsine"}, default="logit"
    ///     What is fitted: the log odds of the shares, with half a cell added to every count, or
    ///     the arcsine of their square root (speckle's ``"asin"``).
    /// robust : bool, default=True
    ///     Moderate a group with an outlying variance less. It changes nothing with fewer than
    ///     10 groups.
    /// memory_limit : str or int or None, default=None
    ///     The most memory collecting the frame may add to the process, as
    ///     ``Atlas.collect`` takes it. The table of counts, groups by samples, is not counted.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    ///
    /// Returns
    /// -------
    /// polars.LazyFrame
    ///     One row per group with a cell counted, in the groups' order (an ``Enum`` column's
    ///     categories, numbers by value, else text sorted): ``group`` (``String``),
    ///     ``overall_share`` (of all cells counted), with ``test`` and ``reference`` also
    ///     ``test_share`` and ``reference_share`` (the mean of the samples' shares) and
    ///     ``share_ratio`` (the first over the second, infinite for a group the reference
    ///     lacks), then ``statistic`` (t, above 0 for a larger share under ``test``; without
    ///     them F), ``p_value`` and ``adjusted_p_value`` (all ``Float64``; null for 0 over 0).
    ///     Collecting it runs the plan and returns a new frame the caller owns (R2), handed to
    ///     Polars without a copy.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an unknown ``method`` or ``transform``, one of ``test`` and
    ///     ``reference`` without the other, both the same, a column named twice, or a
    ///     ``memory_limit`` or ``threads`` that is not accepted. ``CP-E136`` (when collected): a
    ///     condition with a single sample, a sample with two conditions, without one or without
    ///     a labelled cell, only samples of one cell, one condition or one group only, a design without full rank or
    ///     without a replicate, or shares that do not vary between samples.
    /// ResolutionError
    ///     ``CP-E214`` (when collected): ``test`` or ``reference`` is no sample's condition.
    /// MissingMemberError
    ///     ``CP-E109``: a column is not in the plan.
    /// MemoryLimitError
    ///     ``CP-E401``: when collected, the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> cell = cell_column("cell_id")
    /// >>> atlas = scan(store).with_cells(cell_type=cell, donor=cell, condition=cell)
    /// >>> frame = atlas.differential_abundance(
    /// ...     "condition", groupby="cell_type", sample="donor", test="stim", reference="ctrl"
    /// ... )
    /// >>> frame.collect_schema().names()
    /// ['group', 'overall_share', 'test_share', 'reference_share', 'share_ratio', 'statistic', 'p_value', 'adjusted_p_value']
    #[pyo3(signature = (
        condition,
        /,
        *,
        method = "propeller",
        groupby,
        sample,
        test = None,
        reference = None,
        covariates = chain::StringsArgument::EMPTY,
        transform = "logit",
        robust = true,
        memory_limit = None,
        threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    #[gen_stub(override_return_type(type_repr = "polars.LazyFrame", imports = ("polars",)))]
    fn differential_abundance<'py>(
        &self,
        py: Python<'py>,
        condition: String,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"propeller\"]", imports = ("typing",)))]
        method: &str,
        groupby: String,
        sample: String,
        test: Option<String>,
        reference: Option<String>,
        covariates: chain::StringsArgument,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"logit\", \"arcsine\"]", imports = ("typing",)))]
        transform: &str,
        robust: bool,
        #[gen_stub(override_type(type_repr = "builtins.str | builtins.int | None", imports = ()))]
        memory_limit: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] threads: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        const FUNCTION: &str = "differential_abundance";
        chain::differential_abundance_method(method).map_err(|error| to_py_err(py, &error))?;
        let parameters = Propeller {
            condition,
            groupby,
            sample,
            test,
            reference,
            covariates: covariates.strings(py, FUNCTION, "covariates")?,
            transform: chain::share_transform(transform).map_err(|error| to_py_err(py, &error))?,
            robust,
        };
        terminal::memory_limit(py, FUNCTION, memory_limit)?;
        terminal::threads(py, FUNCTION, threads)?;
        differential_abundance::lazy_frame(
            py,
            Arc::clone(&self.plan),
            self.collected.clone(),
            parameters,
            memory_limit.map(|limit| limit.clone().unbind()),
            threads.map(|threads| threads.clone().unbind()),
        )
    }

    /// Run the plan on a device (R7: the device is an argument, not a setting).
    ///
    /// Adds an ``ON_DEVICE`` step. The last ``on`` of a chain sets the device of the
    /// whole plan, the steps before it too; a plan without one runs on the CPU. Steps
    /// before a ``collect()`` are not part of that plan: they have already run, on the
    /// device asked for before it.
    /// ``explain()`` names each step's device, by these fixed rules:
    ///
    /// 1. Steps that only move or select data (``scan``, sinks, ``select_features``,
    ///    ``take_cells``, filters and columns on metadata alone) run on the CPU.
    /// 2. ``"cpu"``: every step on the CPU.
    /// 3. ``"auto"``: each step on the first GPU found with a kernel for it that is
    ///    not measured slower than the CPU, CUDA first, then Metal, Vulkan or DX12
    ///    (wgpu); otherwise on the CPU, and
    ///    ``explain()`` says why (``auto: no gpu found``, ``auto: no gpu kernel``,
    ///    ``auto: cpu faster than metal``). On an Apple GPU ``"auto"`` runs every step
    ///    on the CPU: each Metal kernel was measured slower than cytoplex's CPU (task 12.7),
    ///    so ``"auto"`` there gives the CPU's results; ask for ``"metal"`` to run them.
    /// 4. ``"cuda"``, ``"metal"`` or ``"wgpu"`` (any of Metal, Vulkan, DX12): every
    ///    other step on that GPU. Running the plan raises, before anything is read, if
    ///    the GPU was not found (``CP-E504``) or has no kernel for a step
    ///    (``CP-E501``); ``explain()`` marks those steps. A plan with a step the GPU has
    ///    no kernel for never falls back to the CPU: ask for ``"auto"`` for that.
    /// 5. Blocks live in host memory between steps. A step on a GPU copies each block
    ///    to the GPU and its result back (once per map in a fused pass), so the next step reads it from the host on any
    ///    device, and steps on the GPU and the CPU can follow each other in any order.
    ///    ``explain()`` names these copies on each GPU step (``moves=cpu->metal->cpu``).
    ///
    /// GPUs are found only by a cytoplex built with the ``cuda`` or ``wgpu`` feature. Today
    /// ``normalize_total`` and ``log1p`` have GPU kernels (task 9.2), and so do the QC
    /// metrics ``qc.total_counts``,
    /// ``qc.features_detected``, ``qc.total_counts_in`` and ``qc.percent_counts_in``
    /// (task 9.10): a ``with_cells`` or ``filter`` step whose expressions read only
    /// these and metadata columns runs on the GPU (its metrics there, the rest of the
    /// step on the host); one that also reads a feature's values has no GPU kernel. A GPU
    /// computes in ``float32`` (Metal has no ``float64``), so its values are within 1e-6
    /// relative of the CPU's, not always the same bits (QC metrics of a ``uint32``
    /// counts layer are), and ``explain()`` notes it on each such step (``within 1e-6
    /// of cpu``); a GPU gives the same bits run to run. ``pca`` and ``neighbors`` with
    /// ``search="exact"`` run on any GPU too (task 9.8): ``pca``'s products are
    /// ``float32`` where the CPU's are ``float64``, so its result is within the PCA
    /// parity tolerances of the CPU's (``within 1e-3 of cpu``); exact neighbours take
    /// their candidates from the GPU and are ranked on the host with the CPU's
    /// distances, so the graph equals the CPU's (``equal to cpu``). Approximate
    /// neighbours have no GPU kernel. The data size plays no part in the rules,
    /// and steps on the CPU give the same bits whatever device was asked for (R11).
    ///
    /// Parameters
    /// ----------
    /// device : {"cpu", "auto", "cuda", "wgpu", "metal"}
    ///     The device the plan's steps run on.
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; this one is unchanged. Nothing is read or copied.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: any other device name; ``CP-E216``: the plan ends in a sink.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).on(device="cpu").estimate()["device"]
    /// 'cpu'
    /// >>> plan = scan(store).log1p(layer="counts", into="log").on(device="auto")
    /// >>> "device auto (found: cpu" in plan.explain()
    /// True
    #[pyo3(signature = (*, device))]
    fn on(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"cpu\", \"auto\", \"cuda\", \"wgpu\", \"metal\"]", imports = ("typing",)))]
        device: &str,
    ) -> PyResult<Self> {
        self.derive(
            py,
            DeviceRequest::parse(device).and_then(|device| self.plan.on_device(device)),
        )
    }

    /// Run the plan and keep its result as a new, materialized ``Atlas``.
    ///
    /// The plan's output (its layers, and its cell and feature tables with the computed
    /// columns) is written to a temporary cytoplex store in the system's temporary
    /// directory, and the returned ``Atlas`` scans that store (with this plan's default
    /// layer, if the output has it). The returned plan starts a new chain: a step
    /// given no ``layer=`` reads that default layer, not the layer this plan wrote
    /// last, and ``neighbors`` given no embedding searches ``X_pca``, not the latest
    /// ``pca``'s or ``lsi``'s output (task 7.10); name them, or call ``with_default_layer`` before
    /// ``collect``. The store is deleted when the last ``Atlas`` built
    /// on it is garbage-collected, so ``to_json()`` of such a plan names a store that
    /// lives only as long as the plan. To keep the result, use ``sink_zarr``: the store it
    /// writes also records the steps before the ``collect`` (``provenance()``). A plan
    /// rebuilt from that record shows a ``COLLECT`` step, and running it runs the steps
    /// before it first, on the device they ran on (an ``on()`` after it does not reach
    /// them). The GIL is
    /// released while the plan computes; Ctrl-C cancels the run cleanly.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, such as ``"4GB"``,
    ///     ``"512MiB"`` or a number of bytes: the process's peak resident memory while the
    ///     call runs, minus what it held when the call began. Python, other libraries and
    ///     your own data are not counted. Blocks shrink to fit, and a plan that cannot fit
    ///     raises before any matrix entry is read, naming the limit it needs. ``None``
    ///     runs with the default blocks.
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks, one cell block in flight per
    ///     thread (smaller blocks on more than 2, task 5.14); ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread whenever the run
    ///     moved (cell rows, summed over the passes).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan with one ``SCAN`` step (and ``WITH_DEFAULT_LAYER``) over the
    ///     result; this one is unchanged. The data are copied into the temporary store.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// DeviceError
    ///     ``CP-E502``: the system cannot start ``threads`` threads.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// LineageError
    ///     ``CP-E303``: the plan recomputes a column (``.recompute()``) whose store
    ///     does not hold the plan that computed it.
    /// KeyboardInterrupt
    ///     Ctrl-C while the plan computes; the run has stopped.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).filter(total_counts(layer="counts") >= 7)
    /// >>> print(atlas.collect(threads=1))
    /// SCAN "...atlas.cpx" (1 cells x 3 features)
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    fn collect(
        &self,
        py: Python<'_>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let (store, folder) = crate::stage_collect::collect(
            py,
            "collect",
            &self.plan,
            memory_limit,
            threads,
            progress,
        )?;
        let mut plan = self
            .plan
            .collected(&store)
            .map_err(|error| to_py_err(py, &error))?;
        // One the user set keeps winning over what later steps write; the layer a step
        // wrote last is recorded in the store, where the new plan's names read it.
        if let Some(layer) = self.plan.chosen_layer()
            && plan
                .schema()
                .layers
                .iter()
                .any(|stored| stored.name == layer)
        {
            plan = plan
                .with_default_layer(layer)
                .map_err(|error| to_py_err(py, &error))?;
        }
        Ok(Self {
            plan,
            collected: Some(Arc::new(folder)),
        })
    }

    /// Run the plan and write its output as a new cytoplex store at ``path``.
    ///
    /// Writes the plan's layers, and its cell and feature tables with the computed columns
    /// (derived columns keep their lineage; stale ones are dropped), streaming one cell
    /// block at a time. The store records the layer a gene name reads (the default layer,
    /// else the one written last), and after ``scan`` names read it again. The store is
    /// written next to ``path`` and renamed into place when complete, so a failed or cancelled run leaves nothing (and an overwritten
    /// store is as it was). The GIL is released while the plan computes; Ctrl-C
    /// cancels the run cleanly.
    ///
    /// On the joint level of a store with modalities (``Atlas.modalities``), the new store gets
    /// the joint results and a copy of every modality as it is stored. The steps must then keep
    /// the cells; filter the modalities themselves and save them with
    /// ``cytoplex.sink_modalities``.
    ///
    /// Parameters
    /// ----------
    /// path : str or os.PathLike[str]
    ///     The new store, such as ``"normalized.cpx"``.
    /// layout : {"file", "folder"}, default="file"
    ///     ``"file"`` writes one ``.cpx`` file, which can be copied, sent and uploaded like
    ///     any file; ``"folder"`` a ``.cpx`` folder with the same content. ``scan`` reads both;
    ///     ``pack`` and ``unpack`` turn one into the other.
    /// overwrite : bool, default=False
    ///     Replace a cytoplex store already at ``path``, in either layout, once the new one is
    ///     complete.
    ///     Anything else at ``path`` is never replaced, nor the store or file the plan
    ///     reads, the one before a ``collect()`` or ``aggregate()`` included.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, such as ``"4GB"``,
    ///     ``"512MiB"`` or a number of bytes: the process's peak resident memory while the
    ///     call runs, minus what it held when the call began. Python, other libraries and
    ///     your own data are not counted. Blocks shrink to fit, and a plan that cannot fit
    ///     raises before any matrix entry is read, naming the limit it needs. ``None``
    ///     runs with the default blocks.
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks, one cell block in flight per
    ///     thread (smaller blocks on more than 2, task 5.14); ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread whenever the run
    ///     moved (cell rows, summed over the passes).
    ///
    /// Returns
    /// -------
    /// None
    ///     The data are written to ``path``; this plan is unchanged.
    ///
    /// Raises
    /// ------
    /// StoreInputError
    ///     ``CP-E118``: ``path`` exists and ``overwrite`` is false, it is not a cytoplex
    ///     store, or it is (or lies inside) the store or file the plan reads, the one
    ///     before a ``collect()`` or ``aggregate()`` included. ``CP-E104``: a bad ``layout``.
    /// PlanError
    ///     ``CP-E134``: the plan starts at a store with modalities and a step changed the
    ///     cells, which the modalities would not follow.
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted. ``CP-E216``: the plan already ends in a sink.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// DeviceError
    ///     ``CP-E502``: the system cannot start ``threads`` threads.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// LineageError
    ///     ``CP-E303``: the plan recomputes a column (``.recompute()``) whose store
    ///     does not hold the plan that computed it.
    /// KeyboardInterrupt
    ///     Ctrl-C while the plan computes; the run has stopped and nothing is left.
    ///
    /// Examples
    /// --------
    /// >>> target = store.parent / "normalized.cpx"
    /// >>> scan(store).normalize_total(1e4, layer="counts", into="normalized").sink_zarr(target)
    /// >>> scan(target).layer("normalized").schema()["dtype"]
    /// 'float32'
    /// >>> scan(store).log1p(layer="counts", into="log1p").sink_zarr(target, overwrite=True)
    /// >>> scan(target).layer("log1p").schema()["dtype"]
    /// 'float32'
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        path, /, *, layout = "file", overwrite = false, memory_limit = None, threads = None, progress = None
    ))]
    fn sink_zarr(
        &self,
        py: Python<'_>,
        path: PathBuf,
        #[gen_stub(override_type(type_repr = "typing.Literal['file', 'folder']", imports = ("typing",)))]
        layout: &str,
        overwrite: bool,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let layout = StoreLayout::parse(layout).map_err(|error| to_py_err(py, &error))?;
        // Refused before anything runs, also what a replayed collect() would run first.
        (self.plan.kept_modalities()).map_err(|error| to_py_err(py, &error))?;
        crate::materialize::sink(
            py,
            "sink_zarr",
            &self.plan,
            crate::materialize::zarr(&path),
            SinkMode {
                overwrite,
                layout,
                ..SinkMode::default()
            },
            memory_limit,
            threads,
            progress,
        )
    }

    /// Run the plan and write its output as an ``.h5ad`` file at ``path``, for
    /// scanpy and anndata.
    ///
    /// The layer a gene name reads becomes ``X``: the default layer, else the one written
    /// last (no ``X`` without either). Its name is recorded in
    /// ``uns["cytoplex_x_layer"]``, where ``scan`` and ``convert`` find it. Every other
    /// layer goes under ``layers``, all as CSR; the cell and feature tables with the
    /// computed columns become ``obs`` and ``var``, tissue images ``uns["spatial"]``. The plan is streamed straight into
    /// a temporary file next to ``path`` (an output whose CSR positions might pass
    /// int32 goes through a temporary cytoplex store, exported and deleted); the file is
    /// renamed into place when complete, so a failed or cancelled run leaves
    /// nothing. The GIL is released while the plan computes; Ctrl-C cancels the run
    /// cleanly.
    ///
    /// Parameters
    /// ----------
    /// path : str or os.PathLike[str]
    ///     The new file.
    /// overwrite : bool, default=False
    ///     Replace a file already at ``path``, once the new one is complete. A
    ///     directory is never replaced, nor the store or file the plan reads, the one
    ///     before a ``collect()`` or ``aggregate()`` included.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, such as ``"4GB"``,
    ///     ``"512MiB"`` or a number of bytes: the process's peak resident memory while the
    ///     call runs, minus what it held when the call began. Python, other libraries and
    ///     your own data are not counted. Blocks shrink to fit, and a plan that cannot fit
    ///     raises before any matrix entry is read, naming the limit it needs. ``None``
    ///     runs with the default blocks.
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks, one cell block in flight per
    ///     thread (smaller blocks on more than 2, task 5.14); ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread whenever the run
    ///     moved (cell rows, summed over the passes).
    ///
    /// Returns
    /// -------
    /// None
    ///     The data are written to ``path``; this plan is unchanged.
    ///
    /// Raises
    /// ------
    /// StoreInputError
    ///     ``CP-E123``: ``path`` exists and ``overwrite`` is false, is a directory, or
    ///     is (or lies inside) the store or file the plan reads, the one before a
    ///     ``collect()`` or ``aggregate()`` included.
    ///     ``CP-E124``: a name ``.h5ad`` cannot hold.
    /// PlanError
    ///     ``CP-E133``: the plan starts at a store with modalities, which it would leave
    ///     out; write them all with ``sink_h5mu``, or one of them (``modality``).
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted. ``CP-E216``: the plan already ends in a sink.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// DeviceError
    ///     ``CP-E502``: the system cannot start ``threads`` threads.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// KeyboardInterrupt
    ///     Ctrl-C while the plan computes; the run has stopped and nothing is left.
    ///
    /// Examples
    /// --------
    /// >>> target = store.parent / "pbmc.h5ad"
    /// >>> scan(store).with_default_layer("counts").sink_h5ad(target)
    /// >>> target.exists()
    /// True
    /// >>> scan(store).sink_h5ad(target)
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.StoreInputError: CP-E123: cannot write '...pbmc.h5ad': ...
    #[pyo3(signature = (
        path, /, *, overwrite = false, memory_limit = None, threads = None, progress = None
    ))]
    fn sink_h5ad(
        &self,
        py: Python<'_>,
        path: PathBuf,
        overwrite: bool,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        (self.plan.check_no_modalities("sink_h5ad")).map_err(|error| to_py_err(py, &error))?;
        let target = cytoplex_plan::Sink::H5ad {
            path: path.display().to_string(),
        };
        crate::materialize::sink(
            py,
            "sink_h5ad",
            &self.plan,
            target,
            overwrite.into(),
            memory_limit,
            threads,
            progress,
        )
    }

    /// Write a store with modalities as a MuData file (``.h5mu``) at ``path``, for muon and mudata.
    ///
    /// Call it on the atlas that ``scan`` returns for such a store. Each modality is written as
    /// ``sink_h5ad`` writes it alone, one after another, so the peak memory is about that of the
    /// largest one. The joint cell columns, embeddings and graphs become the global ``obs``,
    /// ``obsm`` and ``obsp`` (joint tissue images ``uns["spatial"]``), with the results of the steps on the joint level, such as a
    /// clustering on a joint embedding. ``mudata.read_h5mu`` opens the file, and ``convert``
    /// makes a store of it again. The file is written next to ``path`` and renamed into place when
    /// complete, so a failed or cancelled run leaves nothing. The GIL is released while the
    /// plans compute; Ctrl-C cancels the run cleanly.
    ///
    /// The steps must keep the cells. To filter, take each modality with ``modality`` and save
    /// them together with ``cytoplex.sink_modalities`` first.
    ///
    /// Parameters
    /// ----------
    /// path : str or os.PathLike[str]
    ///     The new file, such as ``"clean.h5mu"``.
    /// layer : str or Mapping of str to str or None, default=None
    ///     The layer written as ``X``: one name for all modalities, or a name for each, such as
    ///     ``{"rna": "log1p", "protein": "clr"}``. A modality left out, and every one with
    ///     ``None``, gets its default layer, or no ``X`` if its store records none. All other
    ///     layers go under ``layers``.
    /// overwrite : bool, default=False
    ///     Replace a file already at ``path``, once the new one is complete. A
    ///     directory or a cytoplex store is never replaced, nor what the plan reads.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, such as ``"4GB"``, as for
    ///     ``sink_h5ad``. It holds for the whole call: the runs' needs are added up, as the system
    ///     may keep what an earlier one freed.
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread, from the start again for
    ///     each modality and the joint level.
    ///
    /// Returns
    /// -------
    /// None
    ///     The data are written to ``path``; this plan is unchanged.
    ///
    /// Raises
    /// ------
    /// StoreInputError
    ///     ``CP-E123``: ``path`` exists and ``overwrite`` is false, it may not be replaced, or
    ///     it is (or lies inside) the store the plan reads.
    ///     ``CP-E124``: a name ``.h5mu`` cannot hold, or a joint embedding named like a modality.
    /// MissingMemberError
    ///     ``CP-E109``: a modality has no layer of the name given. ``CP-E132``: ``layer`` names a
    ///     modality the store does not have.
    /// PlanError
    ///     ``CP-E135``: the atlas has one matrix and no modalities; use ``sink_h5ad``.
    ///     ``CP-E134``: a step changed the cells, which the modalities would not follow.
    ///     ``CP-E215``: a ``layer``, ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted. ``CP-E216``: the plan already ends in a sink.
    /// CorruptStoreError
    ///     ``CP-E127``: the store was replaced since it was scanned.
    /// MemoryLimitError
    ///     ``CP-E401``: the runs do not fit within ``memory_limit``.
    /// DeviceError
    ///     ``CP-E502``: the system cannot start ``threads`` threads.
    /// KeyboardInterrupt
    ///     Ctrl-C while a plan computes; the run has stopped and nothing is left.
    ///
    /// Warns
    /// -----
    /// UserWarning
    ///     Two modalities have a feature of the same name. The file is right and keeps them
    ///     apart, but ``mudata`` cannot tell them apart by name. The file is in place by then,
    ///     also where warnings are turned into errors.
    ///
    /// Examples
    /// --------
    /// >>> target = multimodal_store.parent / "cite.h5mu"
    /// >>> scan(multimodal_store).sink_h5mu(target, layer="counts")
    /// >>> target.exists()
    /// True
    /// >>> scan(store).sink_h5mu(target, overwrite=True)
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.PlanError: CP-E135: sink_h5mu writes a store with modalities, and the plan on '...' has one matrix...
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        path, /, *, layer = None, overwrite = false, memory_limit = None, threads = None, progress = None
    ))]
    fn sink_h5mu(
        &self,
        py: Python<'_>,
        path: PathBuf,
        #[gen_stub(override_type(type_repr = "builtins.str | collections.abc.Mapping[builtins.str, builtins.str] | None", imports = ("builtins", "collections.abc")))]
        layer: Option<&Bound<'_, PyAny>>,
        overwrite: bool,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::sink_h5mu::sink_h5mu(
            py,
            &self.plan,
            &path,
            layer,
            overwrite,
            memory_limit,
            threads,
            progress,
        )
    }

    /// Run the plan and return its output as an ``anndata.AnnData``, for scanpy and
    /// for plotting with cellestial (cytoplex draws no plots).
    ///
    /// The ``AnnData`` holds what ``sink_h5ad`` writes, with scanpy's names: the
    /// layer a gene name reads as ``X`` (the default layer, else the one written last; no
    /// ``X`` without either) and the other layers under
    /// ``layers``, all CSR (nothing is densified, R8); the cell and feature tables with
    /// the computed columns as ``obs`` and ``var`` (``Enum`` columns, such as
    /// ``leiden`` labels or ``concat``'s ``sample``, as categoricals in their category
    /// order); every cell embedding in ``obsm`` as ``X_<name>`` (``pca`` becomes
    /// ``X_pca``; a name already starting with ``X_`` is kept, and so are ``spatial``, the tissue
    /// coordinates, and ``pca`` next to ``X_pca``); feature embeddings in
    /// ``varm`` and cell graphs in ``obsp`` under their own names. ``uns`` holds the tissue
    /// images, if any, in ``spatial`` as scanpy and squidpy keep them, and
    /// ``cytoplex_x_layer``, the name of the layer in ``X``, which ``from_anndata`` gives it
    /// again. After changing ``X``, pass another ``layer=`` there, or delete the entry.
    /// The plan runs once, into a temporary ``.h5ad`` deleted before returning. The
    /// GIL is released while the plan computes; Ctrl-C cancels the run cleanly.
    ///
    /// Parameters
    /// ----------
    /// var_names : str or None, default=None
    ///     A text feature column (``String`` or ``Enum``) whose values become
    ///     ``var_names``, such as ``"symbol"`` to name features by symbol as scanpy's
    ///     ``read_10x_h5`` does. Repeated values are made unique as
    ///     ``AnnData.var_names_make_unique`` does (a numbered suffix such as ``-1``
    ///     on later occurrences, skipping one a feature already has) and a feature with no
    ///     value keeps its feature ID; the feature IDs move to the ``var`` column
    ///     ``feature_id``, where ``from_anndata`` and ``convert`` find them again. ``None``
    ///     keeps the feature IDs.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, such as ``"4GB"``,
    ///     ``"512MiB"`` or a number of bytes: the process's peak resident memory while the
    ///     call runs, minus what it held when the call began. Python, other libraries and
    ///     your own data are not counted. Blocks shrink to fit, and a plan that cannot fit
    ///     raises before any matrix entry is read, naming the limit it needs. ``None``
    ///     runs with the default blocks. The returned
    ///     ``AnnData`` counts too, whole; a module the call imports (anndata, the first
    ///     time) does not.
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks, one cell block in flight per
    ///     thread (smaller blocks on more than 2, task 5.14); ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread whenever the run
    ///     moved (cell rows, summed over the passes).
    ///
    /// Returns
    /// -------
    /// anndata.AnnData
    ///     A new object the caller owns (R2): anndata reads every array from the
    ///     temporary file into new memory. This plan is unchanged.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E133``: the plan starts at a store with modalities, which it would leave
    ///     out; export one of them (``modality``).
    ///     ``CP-E215``: ``var_names`` is not a text feature column of the plan, or a
    ///     ``memory_limit``, ``threads`` or ``progress`` that is not accepted.
    ///     ``CP-E216``: the plan already ends in a sink.
    /// StoreInputError
    ///     ``CP-E124``: a name ``.h5ad`` cannot hold.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// DeviceError
    ///     ``CP-E502``: the system cannot start ``threads`` threads.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// ModuleNotFoundError
    ///     anndata is not installed (``pip install "cytoplex[plot]"``); checked before
    ///     anything is read.
    /// KeyboardInterrupt
    ///     Ctrl-C while the plan computes; the run has stopped and nothing is left.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_default_layer("counts")
    /// >>> adata = atlas.to_anndata(var_names="symbol")
    /// >>> adata.shape
    /// (2, 3)
    /// >>> list(adata.var_names), list(adata.var["feature_id"])
    /// (['CD3E', 'CD4', 'MS4A1'], ['ENSG01', 'ENSG02', 'ENSG03'])
    /// >>> pca = atlas.pca(into="pca", n_components=1, seed=0)
    /// >>> list(pca.to_anndata().obsm)
    /// ['X_pca']
    #[pyo3(signature = (*, var_names = None, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "anndata.AnnData", imports = ("anndata",)))]
    fn to_anndata<'py>(
        &self,
        py: Python<'py>,
        var_names: Option<&str>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::to_anndata::to_anndata(py, &self.plan, var_names, memory_limit, threads, progress)
    }

    /// Call ``function`` with this plan, so it fits inside a method chain.
    ///
    /// ``atlas.pipe(function, *args, **kwargs)`` is ``function(atlas, *args, **kwargs)``.
    /// It adds no step to the plan: ``explain()`` and ``to_json()`` show only what the
    /// function did.
    ///
    /// Parameters
    /// ----------
    /// function : callable
    ///     Called with this ``Atlas`` first, then ``args`` and ``kwargs``.
    /// *args : object
    ///     Positional arguments passed on to ``function``.
    /// **kwargs : object
    ///     Keyword arguments passed on to ``function``.
    ///
    /// Returns
    /// -------
    /// object
    ///     What ``function`` returns, the same object (often a new ``Atlas``). This plan is
    ///     unchanged; nothing is read or copied, unless ``function`` does it.
    ///
    /// Raises
    /// ------
    /// ExpressionError
    ///     ``CP-E205``: ``function`` cannot be called.
    /// Exception
    ///     Any exception ``function`` raises, unchanged.
    ///
    /// Examples
    /// --------
    /// >>> def normalize(atlas: Atlas, target_sum: float) -> Atlas:
    /// ...     return atlas.normalize_total(target_sum).log1p()
    /// >>> atlas = scan(store).with_default_layer("counts")
    /// >>> piped = atlas.pipe(normalize, target_sum=1e4)
    /// >>> piped.to_json() == normalize(atlas, target_sum=1e4).to_json()
    /// True
    #[pyo3(signature = (function, *args, **kwargs))]
    #[gen_stub(override_return_type(type_repr = "_T", imports = ()))]
    fn pipe<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(type_repr = "collections.abc.Callable[typing.Concatenate[Atlas, _P], _T]", imports = ("collections.abc", "typing")))]
        function: &Bound<'py, PyAny>,
        #[gen_stub(override_type(type_repr = "_P.args", imports = ()))] args: &Bound<'py, PyTuple>,
        #[gen_stub(override_type(type_repr = "_P.kwargs", imports = ()))] kwargs: Option<
            &Bound<'py, PyDict>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if !function.is_callable() {
            let error = wrong_type("pipe", "a function that takes the atlas", function);
            return Err(to_py_err(py, &error));
        }
        let arguments = std::iter::once(slf.as_any().clone()).chain(args.iter());
        function.call(PyTuple::new(py, arguments.collect::<Vec<_>>())?, kwargs)
    }

    /// Plots of this atlas, drawn by cellestial (scanpy's ``sc.pl``).
    ///
    /// ``atlas.pl.umap(key="leiden")`` is ``cellestial.umap(atlas, key="leiden")``: cytoplex
    /// draws nothing itself. ``dir(atlas.pl)`` lists the plots, those of the installed
    /// cellestial that read an atlas, and ``help(atlas.pl.umap)`` shows cellestial's
    /// documentation. Only the columns a plot needs are read.
    ///
    /// Every plot runs this plan. Where it still has a ``umap`` or a ``leiden`` to compute,
    /// each plot computes it again: ``collect()`` it once, or write it with ``sink_zarr``
    /// and plot the store (docs/plotting.md).
    ///
    /// Returns
    /// -------
    /// Plots
    ///     The plots, bound to this plan; nothing is read or imported until one is called.
    ///     Its attributes raise ``ModuleNotFoundError`` without cellestial
    ///     (``pip install "cytoplex[plot]"``), ``PackageVersionError`` (``CP-E702``) for
    ///     one too old, and ``PlotNotFoundError`` (``CP-E701``) for a name that is no
    ///     plot of an atlas.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_default_layer("counts")
    /// >>> atlas.pl
    /// Atlas.pl: cellestial's plots of this atlas, such as .umap(key=...); dir() lists them
    #[getter]
    #[gen_stub(override_return_type(type_repr = "Plots", imports = ()))]
    fn pl<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("cytoplex._plots")?
            .getattr("Plots")?
            .call1((slf,))
    }

    /// The cell table: a read-only, lazy handle (nothing is read).
    ///
    /// Returns
    /// -------
    /// Table
    ///     A new handle on this plan's cell table.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).cells.names()
    /// ['cell_id']
    #[getter]
    fn cells(&self) -> PyTable {
        PyTable::new(
            cytoplex_plan::Table::new(&self.plan, cytoplex_core::Axis::Cells),
            self.collected.clone(),
        )
    }

    /// The feature table: a read-only, lazy handle (nothing is read).
    ///
    /// Returns
    /// -------
    /// Table
    ///     A new handle on this plan's feature table.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).features.names()
    /// ['feature_id', 'symbol', 'feature_type']
    #[getter]
    fn features(&self) -> PyTable {
        PyTable::new(
            cytoplex_plan::Table::new(&self.plan, cytoplex_core::Axis::Features),
            self.collected.clone(),
        )
    }

    /// A layer, as a read-only, lazy matrix handle (nothing is read).
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of a layer of the store, as stored (case-sensitive).
    ///
    /// Returns
    /// -------
    /// Matrix
    ///     A new handle on the layer.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: the store has no layer named ``name``.
    /// StoreInputError
    ///     ``CP-E131``: the store has several modalities, so its layers are in those
    ///     (``modality``).
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layer("counts").schema()
    /// {'name': 'counts', 'dtype': 'uint32', 'nnz': 3}
    #[pyo3(signature = (name, /))]
    fn layer(&self, py: Python<'_>, name: &str) -> PyResult<PyMatrix> {
        cytoplex_plan::Matrix::new(&self.plan, name)
            .map(|handle| PyMatrix::new(handle, self.collected.clone()))
            .map_err(|error| to_py_err(py, &error))
    }

    /// An embedding, as a read-only, lazy handle (nothing is read).
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of an embedding of the store, as stored (case-sensitive).
    ///
    /// Returns
    /// -------
    /// Embedding
    ///     A new handle on the embedding.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: the store has no embedding named ``name``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).embedding("X_pca")
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.MissingMemberError: CP-E109: no embedding named 'X_pca' in the store at '...'...
    #[pyo3(signature = (name, /))]
    fn embedding(&self, py: Python<'_>, name: &str) -> PyResult<PyEmbedding> {
        cytoplex_plan::Embedding::new(&self.plan, name)
            .map(|handle| PyEmbedding::new(handle, self.collected.clone()))
            .map_err(|error| to_py_err(py, &error))
    }

    /// Read a tissue image into memory, whole or a part of it.
    ///
    /// Images come with an ``.h5ad`` file, an AnnData ``.zarr`` folder or an ``AnnData`` that has
    /// them in ``uns["spatial"]``, where scanpy and squidpy keep them. Only this method reads
    /// their pixels, and of a store only the chunks of 512 x 512 that ``crop`` touches.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of the image, such as ``"hires"`` or ``"lowres"`` (see ``images``).
    /// library : str, optional
    ///     The tissue section. Needed only if the atlas has several.
    /// crop : tuple of int, optional
    ///     ``(left, right, top, bottom)`` in pixels of this image, ``right`` and ``bottom`` not
    ///     included. The whole image by default.
    /// memory_limit : str or int, optional
    ///     The most memory the pixels may take, such as ``"2GB"`` or a number of bytes; checked
    ///     before any is read. No limit by default.
    ///
    /// Returns
    /// -------
    /// TissueImage
    ///     A new object with the ``pixels`` as a NumPy array of its own (a copy of the stored
    ///     ones), the ``scale`` and the ``spot_diameter``. Both are those of the whole image,
    ///     also with ``crop``.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: the atlas has no such library or image.
    /// PlanError
    ///     ``CP-E215``: several libraries and no ``library``, or a ``crop`` outside the image.
    /// MemoryLimitError
    ///     ``CP-E401``: the pixels need more than ``memory_limit``.
    /// CorruptStoreError
    ///     ``CP-E126``: a file of the image is missing or damaged.
    ///
    /// Notes
    /// -----
    /// Runs nothing. A cell at ``(x, y)`` of the embedding ``spatial`` lies at column
    /// ``x * scale`` and row ``y * scale`` of the whole image.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(tissue_store)
    /// >>> image = atlas.image("hires", crop=(10, 30, 0, 25))
    /// >>> image.pixels.shape, image.scale
    /// ((25, 20, 3), 0.5)
    #[pyo3(signature = (name, /, *, library=None, crop=None, memory_limit=None))]
    fn image(
        &self,
        py: Python<'_>,
        name: &str,
        library: Option<&str>,
        crop: Option<(i64, i64, i64, i64)>,
        #[gen_stub(override_type(type_repr = "builtins.str | builtins.int | None", imports = ("builtins",)))]
        memory_limit: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTissueImage> {
        crate::images::read_image(py, &self.plan, name, library, crop, memory_limit)
    }

    /// The scale factors of a tissue section, under the names scanpy uses.
    ///
    /// Parameters
    /// ----------
    /// library : str, optional
    ///     The tissue section. Needed only if the atlas has several (see ``images``).
    ///
    /// Returns
    /// -------
    /// dict of str to float
    ///     A new dict, as in ``adata.uns["spatial"][library]["scalefactors"]``:
    ///     ``tissue_<image>_scalef`` for each image, ``spot_diameter_fullres`` and any others.
    ///     Reads no pixels.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: the atlas has no such library, or no images at all.
    /// PlanError
    ///     ``CP-E215``: the atlas has several libraries and ``library`` is not given.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).scale_factors()["tissue_hires_scalef"]
    /// 0.5
    #[pyo3(signature = (library=None, /))]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, builtins.float]", imports = ("builtins",)))]
    fn scale_factors<'py>(
        &self,
        py: Python<'py>,
        library: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::images::scale_factors(py, &self.plan, library)
    }

    /// A graph, as a read-only, lazy handle (nothing is read).
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of a graph of the store, as stored (case-sensitive).
    ///
    /// Returns
    /// -------
    /// Graph
    ///     A new handle on the graph.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E109``: the store has no graph named ``name``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).graph("connectivities")
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.MissingMemberError: CP-E109: no graph named 'connectivities' in the store at '...'...
    #[pyo3(signature = (name, /))]
    fn graph(&self, py: Python<'_>, name: &str) -> PyResult<PyGraph> {
        cytoplex_plan::Graph::new(&self.plan, name)
            .map(|handle| PyGraph::new(handle, self.collected.clone()))
            .map_err(|error| to_py_err(py, &error))
    }

    /// One modality of a store with several, as an ordinary atlas.
    ///
    /// Each modality has its own cells, features, layers, embeddings and graphs, and every
    /// method of ``Atlas`` works on it. The new plan starts at the modality, so its cell table
    /// holds the modality's own columns. Bring in the shared ones of the store with
    /// ``join_cells``. It is what ``scan("<store>/modalities/<name>")`` gives, also for a store
    /// that is one file. After ``collect()`` it is still the modality of the store scanned;
    /// what the steps before computed stays in the collected atlas. To save changed modalities
    /// together, use ``cytoplex.sink_modalities``.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of a modality, one of ``modalities`` (case-sensitive).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan with one ``SCAN`` step. Only the modality's metadata is read (its
    ///     ``schema.json``, feature IDs and symbols), nothing is copied.
    ///
    /// Raises
    /// ------
    /// MissingMemberError
    ///     ``CP-E132``: the store has no modality named ``name``; the message lists those it
    ///     has. ``CP-E109``: it has none at all.
    /// PlanError
    ///     ``CP-E215``: this atlas already has steps, which the modality would not have, or a
    ///     step before ``collect()`` changed its cells.
    /// CorruptStoreError
    ///     ``CP-E127``: the store was replaced since it was scanned.
    ///
    /// Examples
    /// --------
    /// >>> cite = scan(multimodal_store)
    /// >>> rna = cite.modality("rna")
    /// >>> rna.shape
    /// (2, 3)
    /// >>> rna.log1p(layer="counts").layers
    /// ['counts', 'log1p']
    /// >>> cite.modality("adt")
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.MissingMemberError: CP-E132: no modality named 'adt' in the store at '...'; it has 'rna', 'protein'...
    #[pyo3(signature = (name, /))]
    fn modality(&self, py: Python<'_>, name: &str) -> PyResult<Self> {
        let root = (self.plan.modality_scan(name)).map_err(|error| to_py_err(py, &error))?;
        let source = py
            .detach(|| {
                let store = cytoplex_exec::scan_source(root);
                store.check_schema(root.schema())?;
                store.modality(name)
            })
            .map_err(|error| to_py_err(py, &error))?;
        Ok(Self {
            plan: open_source(py, &source)?,
            collected: None,
        })
    }

    /// One value of every cell (or feature) of the plan's output, as a Polars ``Series``.
    ///
    /// Runs the plan now, computing only what the column reads (R1): no other layer is
    /// read, and nothing is written. Its names are resolved
    /// against this plan when called (R6), so a typo fails before anything runs.
    ///
    /// Parameters
    /// ----------
    /// column : str, CellExpr, ColExpr or FeatureExpr
    ///     A name, as ``col`` takes it (a cell column such as ``"total_counts"``, a feature
    ///     ID or symbol such as ``"CD3E"``, or a full name such as ``"meta:cell_type"`` or
    ///     ``"log1p:ENSG01"``), or an expression. Names are read on the cells. A
    ///     ``FeatureExpr`` gives one value per feature instead of per cell.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan runs.
    ///
    /// Returns
    /// -------
    /// polars.Series
    ///     A new series the caller owns (R2): one row per cell (``cell_ids()`` order) or,
    ///     for a ``FeatureExpr``, per feature (``feature_ids()`` order). It is named
    ///     ``column`` for a name, and the expression's text for an expression. A sparse
    ///     value that is absent is 0 (R9). A stored text column is an ``Enum`` with its
    ///     stored categories, also when the plan keeps no cells; labels the plan computes
    ///     (``leiden``, ``metacells``) are then an ``Enum`` without categories.
    ///     Handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210`` (with close matches), ``CP-E201``, ``CP-E204``, ``CP-E211`` and the
    ///     other errors of ``resolve``.
    /// ExpressionError
    ///     ``CP-E205``: ``column`` is not a ``str`` or an expression.
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_default_layer("counts")
    /// >>> atlas.pull("ENSG01").to_list()
    /// [5, 0]
    /// >>> atlas.pull(col("CD3E", by="symbol") * 2).to_list()
    /// [10.0, 0.0]
    /// >>> atlas.pull(feature_column("symbol")).to_list()
    /// ['CD3E', 'CD4', 'MS4A1']
    #[pyo3(signature = (column, /, *, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.Series", imports = ("polars",)))]
    fn pull<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "builtins.str | CellExpr[ExprDtype] | FeatureExpr[ExprDtype] | ColExpr[ExprDtype]", imports = ()))]
        column: &Bound<'py, PyAny>,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        if let Ok(expression) = column.cast::<PyFeatureExpr>() {
            let expression = expression.get().core().clone();
            let name = expression.to_string();
            return data_access::pull_features_column(
                py,
                "Atlas.pull",
                &self.plan,
                name,
                expression,
                args,
            );
        }
        let (name, expression) = cell_expression(py, "Atlas.pull", column)?;
        data_access::pull_cells(py, "Atlas.pull", &self.plan, name, expression, args)
    }

    /// Values of every cell of the plan's output, as a Polars ``DataFrame`` with
    /// ``cell_id`` first.
    ///
    /// Runs the plan now, computing only what the columns read (R1); nothing is
    /// written. Each name is resolved against this plan when called (R6).
    ///
    /// Parameters
    /// ----------
    /// *columns : str
    ///     Names, as ``pull`` takes them; each column is named as written.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan runs.
    /// **named : str, CellExpr or ColExpr
    ///     More columns, each a name or a cell expression, in a column named by its
    ///     keyword (after the positional ones). ``memory_limit``, ``threads`` and
    ///     ``progress`` are taken by the arguments above.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame the caller owns (R2): ``cell_id`` (``String``), then one column per
    ///     name in the order given, one row per cell in ``cell_ids()`` order. Even one
    ///     name gives a frame (R3). A sparse value that is absent is 0 (R9). A stored
    ///     text column is an ``Enum`` with its stored categories, also when the plan keeps
    ///     no cells; labels the plan computes (``leiden``, ``metacells``) are then an
    ///     ``Enum`` without categories.
    ///     Handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210`` (with close matches), ``CP-E201``, ``CP-E204``, ``CP-E211`` and the
    ///     other errors of ``resolve``.
    /// ExpressionError
    ///     ``CP-E205``: a positional column that is not a ``str``, or a keyword one that
    ///     is not a ``str``, ``CellExpr`` or ``ColExpr``.
    /// PlanError
    ///     ``CP-E215``: no column, a name given twice or ``cell_id``, or a
    ///     ``memory_limit``, ``threads`` or ``progress`` that is not accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).with_default_layer("counts")
    /// >>> frame = atlas.select("ENSG01", n_counts=total_counts())
    /// >>> frame.columns
    /// ['cell_id', 'ENSG01', 'n_counts']
    /// >>> frame.rows()
    /// [('AAAC-1', 5, 6.0), ('AAAG-1', 0, 7.0)]
    #[pyo3(signature = (*columns, memory_limit = None, threads = None, progress = None, **named))]
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn select<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "builtins.str", imports = ()))] columns: &Bound<
            'py,
            PyTuple,
        >,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.str | CellExpr[ExprDtype] | ColExpr[ExprDtype]", imports = ()))]
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut expressions = Vec::new();
        for column in columns.iter() {
            let Ok(name) = column.cast::<PyString>() else {
                let error = wrong_type(
                    "Atlas.select",
                    "a name (str); pass an expression as a keyword, select(name=expression)",
                    &column,
                );
                return Err(to_py_err(py, &error));
            };
            let name = name.to_cow()?.into_owned();
            let expression = CellExpr::col(&name).map_err(|error| to_py_err(py, &error))?;
            expressions.push((name, expression));
        }
        for (name, value) in named.into_iter().flatten() {
            let (_, expression) = cell_expression(py, "Atlas.select", &value)?;
            expressions.push((name.extract::<String>()?, expression));
        }
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        data_access::select_cells(py, "Atlas.select", &self.plan, "columns", expressions, args)
    }

    /// Features' values in every cell of the plan's output, as a Polars ``DataFrame`` with
    /// ``cell_id`` first: one column per feature, named as given.
    ///
    /// The way to read features by symbol: ``pull_features(["CD3E"], by="symbol")``. Each
    /// symbol is resolved to its feature ID when called (R6). Runs the plan now, reading
    /// only ``layer`` (R1); nothing is written.
    ///
    /// Parameters
    /// ----------
    /// features : list of str
    ///     Feature IDs, or symbols with ``by="symbol"``.
    /// layer : str or None, default=None
    ///     The layer to read; ``None`` for the plan's default layer.
    /// by : {"id", "symbol"}, default="id"
    ///     Whether ``features`` holds feature IDs or symbols. A symbol must name exactly
    ///     one feature (``CP-E204`` lists the features otherwise).
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does not
    ///     depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan runs.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame the caller owns (R2): ``cell_id``, then one column per feature, one
    ///     row per cell in ``cell_ids()`` order, in the layer's dtype. One feature still
    ///     gives a frame (R3). An absent sparse value is 0 (R9).
    ///     Handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210`` (an unknown feature or symbol, with close matches), ``CP-E204`` (a
    ///     symbol of several features), ``CP-E203`` (a feature removed by an earlier step),
    ///     ``CP-E211`` (no ``layer`` and no default layer), ``CP-E214`` (``by`` not
    ///     ``"id"`` or ``"symbol"``).
    /// MissingMemberError
    ///     ``CP-E109``: no layer named ``layer``.
    /// PlanError
    ///     ``CP-E215``: ``features`` is not a list of str, is empty or names a feature
    ///     twice, or a ``memory_limit``, ``threads`` or ``progress`` that is not accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store)
    /// >>> atlas.pull_features(["CD3E", "CD4"], layer="counts", by="symbol").rows()
    /// [('AAAC-1', 5, 0), ('AAAG-1', 0, 7)]
    #[pyo3(signature = (
        features, /, *, layer = None, by = "id", memory_limit = None, threads = None, progress = None
    ))]
    #[allow(clippy::too_many_arguments)]
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn pull_features<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[builtins.str]", imports = ("collections.abc",)))]
        features: &Bound<'py, PyAny>,
        layer: Option<&str>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"id\", \"symbol\"]", imports = ("typing",)))]
        by: &str,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let function = "Atlas.pull_features";
        let features = chain::strings(py, function, "features", features)?;
        let layer = layer.map(str::to_owned);
        let by_symbol = by_symbol(py, function, by)?;
        let columns = features
            .into_iter()
            .map(|feature| {
                let expression = if by_symbol {
                    CellExpr::col_by_symbol(layer.clone(), &feature)?
                } else {
                    CellExpr::feature_values(layer.clone(), feature.clone())
                };
                Ok((feature, expression))
            })
            .collect::<Result<_, CytoplexError>>()
            .map_err(|error| to_py_err(py, &error))?;
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        data_access::select_cells(py, function, &self.plan, "features", columns, args)
    }

    /// The names this plan resolves for a cell, as a Polars ``DataFrame``; reads no data.
    ///
    /// One row per cell column (``meta:<column>``), per feature of each layer
    /// (``<layer>:<feature_id>``, with the feature's symbol) and per component of each cell
    /// embedding (``<embedding>:<component>``): the full names ``col``, ``pull`` and
    /// ``select`` take (docs/col_names.md). Features removed by ``select_features`` are
    /// left out; after a filter on data (``filter`` with a ``FeatureExpr``) the features
    /// are those that may remain, known only when the plan runs.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame: ``name`` (``String``), ``kind`` (``"cell column"``,
    ///     ``"feature"`` or ``"embedding component"``) and ``symbol`` (``String``, null
    ///     except for features with a symbol). Nothing is read from the store.
    ///     Handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Examples
    /// --------
    /// >>> frame = scan(store).names()
    /// >>> frame["name"].to_list()
    /// ['meta:cell_id', 'counts:ENSG01', 'counts:ENSG02', 'counts:ENSG03']
    /// >>> frame.row(1)
    /// ('counts:ENSG01', 'feature', 'CD3E')
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let frame = data_access::names(&self.plan).map_err(|error| {
            let error = CytoplexError::CorruptTable {
                path: self.plan.root().source().to_owned(),
                problem: format!("listing the names failed: {error}"),
            };
            to_py_err(py, &error)
        })?;
        handoff::to_polars(py, frame)
    }

    /// The schema of the plan's output, as a ``dict``; reads no data.
    ///
    /// What the plan knows of its output without running: its sizes, the columns of
    /// both tables and every layer, embedding and graph, steps of the plan included (a
    /// column added by ``with_cells``, a layer written by ``log1p``). It has the keys
    /// of the store's ``schema.json`` (format.md section 8) and is built from the
    /// schema read when the plan was built.
    ///
    /// Returns
    /// -------
    /// AtlasSchema
    ///     A new dict the caller owns: ``n_cells`` and ``n_features`` (``None`` when only
    ///     running the plan can tell, after a filter on that axis), ``tiling``
    ///     (``cell_block_size``, ``feature_block_size``), ``default_layer`` (as the
    ///     property), ``cells`` and ``features`` (as
    ///     ``Table.schema()``), the lists ``layers``, ``embeddings`` and ``graphs``
    ///     (as the handles' ``schema()``), stored members first, then those the plan adds
    ///     in plan order (a written store sorts them by name), and the list
    ///     ``modalities``, in the store's order: the ``name`` of each and ``same_cells``,
    ///     whether it has exactly this atlas's stored cells in the same order.
    ///     ``modality(name).schema()`` describes one. As for the handles, an ``nnz`` is an
    ///     upper bound once a step changes the cells or features or builds the member
    ///     (``estimate()`` of the handle then says ``None``), a stored column that a step
    ///     made stale is still listed (a run drops it), and a column the plan computes has
    ///     no ``lineage`` yet.
    ///     Nothing is read from the store.
    ///
    /// Examples
    /// --------
    /// >>> schema = scan(store).schema()
    /// >>> schema["n_cells"], schema["n_features"]
    /// (2, 3)
    /// >>> schema["layers"]
    /// [{'name': 'counts', 'dtype': 'uint32', 'nnz': 3}]
    /// >>> [column["name"] for column in schema["features"]["columns"]]
    /// ['feature_id', 'symbol', 'feature_type']
    /// >>> kept = scan(store).filter(cell_column("cell_id") != "AAAC-1")
    /// >>> kept.schema()["n_cells"] is None
    /// True
    #[gen_stub(override_return_type(type_repr = "AtlasSchema", imports = ()))]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::handles::atlas_schema_dict(py, &self.plan)
    }

    /// The first ``n`` rows of the plan's cell table, from metadata alone.
    ///
    /// A look at the cells the plan gives without running it over the matrix: only the
    /// store's cell and feature tables are read, never a layer, an embedding or a graph.
    /// Steps on metadata are applied (a ``filter`` or ``with_cells`` on stored
    /// columns, ``take_cells``), and steps the cell table does not depend on are left
    /// out (``log1p``, ``pca``). A plan whose cell table needs the data (a QC column,
    /// a filter of cells or features on expression values, a clustering) is refused: run
    /// it with ``cells.to_polars()`` or ``select``.
    ///
    /// Parameters
    /// ----------
    /// n : int, default=5
    ///     The most rows to return, 0 or more.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame the caller owns (R2): ``cell_id``, then the columns
    ///     ``cells.to_polars()`` gives (a stored column that a step made stale is
    ///     left out, as there), for the first ``n`` cells of the plan's output in
    ///     store order (fewer when the plan keeps fewer), with the dtypes ``select``
    ///     gives.
    ///     Handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E219``: the plan's cell table depends on a step that reads a layer, an
    ///     embedding or a graph (the message names the step and what it reads);
    ///     ``CP-E215``: ``n`` is not an int of 0 or more.
    /// CorruptStoreError
    ///     ``CP-E127``: the store changed since it was scanned.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).peek(1).rows()
    /// [('AAAC-1',)]
    /// >>> scan(store).filter(cell_column("cell_id") != "AAAC-1").peek().rows()
    /// [('AAAG-1',)]
    /// >>> scan(store).with_cells(total=total_counts(layer="counts")).peek()
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.PlanError: CP-E219: peek() reads metadata only, but this plan's cell table needs 'layer:counts', which 'with_cells' reads...
    #[pyo3(signature = (n = None, /))]
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn peek<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] n: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = chain::optional_integer(py, "peek", "n", n, 0)?.unwrap_or(5);
        data_access::peek(py, &self.plan, usize::try_from(n).unwrap_or(usize::MAX))
    }

    /// The cell IDs of the plan's output, in order, as a Polars ``Series``.
    ///
    /// Reads the store's cell IDs in place when no step changes the cells; runs the plan
    /// (reading only what its filters read) otherwise.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core.
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` while the plan runs; never when nothing
    ///     runs.
    ///
    /// Returns
    /// -------
    /// polars.Series
    ///     A new ``String`` series named ``cell_id`` the caller owns (R2): the row order
    ///     of every cell result (``select``, ``cells.to_polars()``).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// CorruptStoreError
    ///     ``CP-E127``: the store changed since it was scanned.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).cell_ids().to_list()
    /// ['AAAC-1', 'AAAG-1']
    /// >>> scan(store).filter(total_counts(layer="counts") > 6).cell_ids().to_list()
    /// ['AAAG-1']
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.Series", imports = ("polars",)))]
    fn cell_ids<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        let ids = data_access::cell_ids(py, "Atlas.cell_ids", &self.plan, args)?;
        string_series(py, "cell_id", ids)
    }

    /// The feature IDs of the plan's output, in order, as a Polars ``Series``.
    ///
    /// Given by the plan when it knows them (the store's features, or a ``select_features``
    /// selection; nothing is read); runs the plan when a filter on data removes features.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core.
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` while the plan runs; never when nothing
    ///     runs.
    ///
    /// Returns
    /// -------
    /// polars.Series
    ///     A new ``String`` series named ``feature_id`` the caller owns (R2): the feature
    ///     order of every feature result (``features.to_polars()``, a layer's columns).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).feature_ids().to_list()
    /// ['ENSG01', 'ENSG02', 'ENSG03']
    /// >>> scan(store).select_features(["ENSG03", "ENSG01"]).feature_ids().to_list()
    /// ['ENSG03', 'ENSG01']
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.Series", imports = ("polars",)))]
    fn feature_ids<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        let ids = data_access::feature_ids(py, "Atlas.feature_ids", &self.plan, args)?;
        string_series(py, "feature_id", ids)
    }

    /// The number of cells of the plan's output.
    ///
    /// Given by the plan when it knows it (no cell filter or ``take_cells``; nothing is
    /// read); runs the plan, reading only what its filters read, otherwise.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core.
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` while the plan runs; never when nothing
    ///     runs.
    ///
    /// Returns
    /// -------
    /// int
    ///     The cell count.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).count_cells()
    /// 2
    /// >>> scan(store).filter(total_counts(layer="counts") > 6).count_cells()
    /// 1
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    fn count_cells(
        &self,
        py: Python<'_>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        data_access::count(
            py,
            "Atlas.count_cells",
            &self.plan,
            cytoplex_core::Axis::Cells,
            args,
        )
    }

    /// The number of features of the plan's output.
    ///
    /// Given by the plan when it knows it (no filter on feature data; nothing is read);
    /// runs the plan otherwise.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core.
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` while the plan runs; never when nothing
    ///     runs.
    ///
    /// Returns
    /// -------
    /// int
    ///     The feature count.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).count_features()
    /// 3
    /// >>> scan(store).filter(feature_column("symbol") != "CD4").count_features()
    /// 2
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    fn count_features(
        &self,
        py: Python<'_>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        data_access::count(
            py,
            "Atlas.count_features",
            &self.plan,
            cytoplex_core::Axis::Features,
            args,
        )
    }

    /// How the scanned store was made: its ``provenance.json`` (docs/format.md section
    /// 9), as a ``dict``.
    ///
    /// Keys: ``cytoplex_version``, ``dependencies``, ``plan`` (the plan JSON whose output
    /// the store holds, without its sink, or ``None`` for an import; ``provenance()``
    /// rebuilds it), ``source``, ``seeds``, ``device``, ``devices`` (the device asked
    /// for, the devices found and each step's device, as ``explain(format="json")``
    /// gives them, or ``None`` for an import) and ``run`` (start, end and seconds per
    /// step).
    /// It describes the store this plan scans, not the plan's own steps
    /// (``to_json()``). cytoplex stores no free-form metadata such as anndata's ``uns``.
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict the caller owns, read from the store (no matrix data).
    ///
    /// Raises
    /// ------
    /// StoreIOError
    ///     ``CP-E110``: the store has no readable ``provenance.json``; a scanned
    ///     ``.h5ad`` file never has one.
    /// LineageError
    ///     ``CP-E304``: its ``provenance.json`` is not JSON.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).metadata()["source"]["kind"]
    /// 'mtx'
    #[gen_stub(override_return_type(type_repr = "dict[builtins.str, typing.Any]", imports = ("typing",)))]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        data_access::provenance(py, &self.plan)
    }

    /// The plan that wrote the scanned store, rebuilt from its ``provenance.json``
    /// (docs/format.md section 9).
    ///
    /// A store written by ``sink_zarr`` records the plan whose output it holds, with
    /// every name resolved (R6) and every seed (R7). This is that plan, without the
    /// sink: its scan reads the store the original plan read, at the path recorded
    /// then. After a ``collect()`` it has the steps on both sides, with a ``COLLECT``
    /// step between them. Sinking it again with the same cytoplex version writes a store with the same
    /// bytes, apart from the ``run`` object of ``provenance.json`` (start, end and
    /// per-step timings) (R11).
    ///
    /// Returns
    /// -------
    /// Atlas
    ///     A new plan; nothing is read but ``provenance.json`` (no matrix data).
    ///
    /// Raises
    /// ------
    /// LineageError
    ///     ``CP-E304``: the store holds no plan (an import from ``convert``), its
    ///     ``provenance.json`` cannot be read, or the plan scans an ``.h5ad`` file.
    ///
    /// Examples
    /// --------
    /// >>> target = store.parent / "logged.cpx"
    /// >>> scan(store).log1p(layer="counts", into="log1p").sink_zarr(target)
    /// >>> print(scan(target).provenance())
    /// LOG1P "counts" -> "log1p"
    /// SCAN "..." (2 cells x 3 features)
    /// >>> scan(target).provenance().sink_zarr(store.parent / "again.cpx")
    /// >>> scan(store).provenance()
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.LineageError: CP-E304: provenance() cannot rebuild the plan that wrote store '...'...
    fn provenance(&self, py: Python<'_>) -> PyResult<Self> {
        let source = cytoplex_exec::scan_source(self.plan.root());
        py.detach(|| cytoplex_exec::provenance_plan(&source))
            .map(|plan| Self {
                plan,
                collected: None,
            })
            .map_err(|error| to_py_err(py, &error))
    }

    /// Write the plan as JSON text, to store it or send it elsewhere.
    ///
    /// The text is versioned (``"version": 2``) and lists the plan's nodes from the
    /// scan up, each with its stable ID (its position from the scan, 0), the ID of its
    /// input, and its step: the plan method that built it and its arguments with every
    /// name resolved in full (R6). The scan holds the store's location, its schema and
    /// its feature IDs and symbols as read when the plan was built, so ``from_json`` needs
    /// no store. Equal plans write equal text, and ``from_json(atlas.to_json())``
    /// gives back an equal plan.
    ///
    /// Returns
    /// -------
    /// str
    ///     The plan JSON, on one line (a new string; the plan is unchanged). Nothing
    ///     is read.
    ///
    /// Examples
    /// --------
    /// >>> features = feature_column("feature_type") == "Gene Expression"
    /// >>> atlas = scan(store).filter(features)
    /// >>> text = atlas.to_json()
    /// >>> text[:43]
    /// '{"format":"cytoplex-plan","version":2,"node'
    /// >>> print(from_json(text))
    /// FILTER_FEATURES feature_column('feature_type') == 'Gene Expression'
    /// SCAN "..." (2 cells x 3 features)
    fn to_json(&self) -> String {
        self.plan.to_json()
    }

    /// How the plan would run: its logical and optimized trees (task 4.7).
    ///
    /// The logical tree lists the plan's steps from the last down to the scan, each with
    /// its node ID and its parameters, every name resolved in full as the plan stored it
    /// (R6: a ``feature`` or a feature read by symbol shows the feature ID and layer it
    /// names), and, in brackets, a note when the step has a cheaper alternative (a
    /// centred ``scale`` stores every feature of every cell; PCA centres sparse data
    /// implicitly). The optimized tree is the plan optimized with every rule (for a terminal
    /// reading all of its output): one line for what the output reads, then one line per
    /// node from the top down to the scan, each with the logical nodes it came from
    /// (``(node 1, 2)`` for a fused pass) and, in brackets, how it runs: ``device``
    /// (``cpu``, ``cuda``, ``metal``, ``vulkan`` or ``dx12``; with a note in parentheses
    /// when the step does not run on the device ``on`` asked for, such as ``cpu (auto: no
    /// gpu kernel)``, see ``on``), ``passes`` over its input's blocks (with the ``statistics`` passes over
    /// all cells and the ``apply`` pass when there are statistics passes; ``passes<=32`` for
    /// a ``pca``, which stops once its components have settled), and
    /// ``blocks=N cells`` (streamed in blocks of N cells: the store's cell block size,
    /// or smaller on more than 2 ``threads``), ``in memory`` or ``no data``, then
    /// ``input held`` for a step that holds its input in
    /// memory (task 5.12: it reads the store once, and its ``passes`` run over the held
    /// blocks); on the ``SCAN`` line, the store's layers are read once and held for
    /// every pass of the plan (task 12.10: when it passes over the store more than once
    /// and they take at most 4 GiB, or fit ``memory_limit``). A plan that asks for a device other than the CPU shows one more line
    /// before the outputs: ``device auto (found: cpu, metal)``, the device asked for and
    /// the devices found on this machine. ``estimate()`` gives the cost of the whole
    /// plan. Nothing is read.
    ///
    /// Parameters
    /// ----------
    /// format : {"text", "json"}, default="text"
    ///     ``"text"``: the two trees as text, under ``logical plan`` and ``optimized
    ///     plan``. ``"json"``: the same as a dict with ``logical`` (one dict per step:
    ///     ``id``, ``name``, ``parameters``, ``input``, ``note``) and ``optimized``
    ///     (``device``: ``requested``, ``found``; ``outputs``:
    ///     ``node``, ``reads``; ``nodes``: ``index``, ``name``, ``parameters``,
    ///     ``reads`` (a scan's, else ``None``), ``input``, ``origin``, ``device``,
    ///     ``device_note`` (``None`` when it runs as asked), ``moves`` (the route of a
    ///     GPU step's blocks, ``"cpu->metal->cpu"``, else ``None``), ``passes``, ``statistics_passes``,
    ///     ``stops_early`` (the passes are an upper limit: ``pca``), ``apply_pass``, ``blocks`` (``"cells"``,
    ///     ``"in_memory"`` or ``"none"``), ``block_cells`` and ``holds_input``), in the
    ///     text's order.
    /// threads : int or None, default=None
    ///     Show the plan a run on this many threads without ``memory_limit`` uses (task
    ///     5.14: on more than 2 threads one block in flight per thread, each smaller, so
    ///     the cells in flight stay those of 2 store cell blocks); ``None`` shows 2 blocks
    ///     in flight of the store's cell blocks, the same on every machine.
    ///
    /// Returns
    /// -------
    /// str or dict
    ///     A ``str`` for ``format="text"``, a ``dict`` for ``format="json"``; new
    ///     objects each call (the plan is unchanged).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``format`` is not ``"text"`` or ``"json"``.
    ///
    /// Examples
    /// --------
    /// >>> features = feature_column("feature_type") == "Gene Expression"
    /// >>> print(scan(store).filter(features).explain())
    /// logical plan
    ///   node 1 FILTER_FEATURES feature_column('feature_type') == 'Gene Expression' <- node 0
    ///   node 0 SCAN "..." (2 cells x 3 features)
    /// optimized plan
    ///   output #1 reads [...]
    ///   #1 FILTER_FEATURES ... <- #0 (node 1) [device=cpu passes=1 blocks=4096 cells]
    ///   #0 SCAN ... (node 0) [device=cpu passes=1 blocks=4096 cells]
    /// >>> explained = scan(store).filter(features).explain(format="json")
    /// >>> [step["name"] for step in explained["logical"]]
    /// ['FILTER_FEATURES', 'SCAN']
    /// >>> explained["optimized"]["nodes"][0]["passes"]
    /// 1
    /// >>> scan(store).explain(format="json", threads=10)["optimized"]["nodes"][0]["block_cells"]
    /// 820
    #[pyo3(signature = (*, format = "text", threads = None))]
    #[gen_stub(override_return_type(type_repr = "builtins.str", imports = ()))]
    fn explain<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "typing.Literal[\"text\"]", imports = ("typing",)))]
        format: &str,
        threads: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = shown_options(py, "explain", &self.plan, threads)?;
        let explanation = || Explain::new(&self.plan, &self.plan.physical(options));
        match format {
            "text" => explanation().to_string().into_bound_py_any(py),
            "json" => py
                .import("json")?
                .call_method1("loads", (explanation().to_json(),)),
            _ => {
                let error = CytoplexError::InvalidArgument {
                    function: "explain".to_owned(),
                    parameter: "format".to_owned(),
                    value: PyString::new(py, format).repr()?.to_string(),
                    problem: "it is not a format explain writes".to_owned(),
                    accepted: "'text' or 'json'".to_owned(),
                };
                Err(to_py_err(py, &error))
            }
        }
    }

    /// What running the plan would cost, from its schema alone (task 4.6).
    ///
    /// Estimated for the plan as ``explain(threads=threads)`` shows it (every
    /// optimizer rule, a terminal reading all of its output, the CPU; one cell block in
    /// flight per thread, smaller blocks on more than 2 threads, so the cells in flight
    /// stay those of 2 store cell blocks, task 5.14; on more than 2 threads the
    /// estimated peak is high, up to about 1.5x the 2-thread one, never low).
    /// ``passes`` counts the passes over the store's matrix: each statistics pass
    /// streams the data again from the store (once for all of a step's statistics passes
    /// when it holds its input, below), and one more pass delivers what is read from the
    /// stream. A ``pca`` is counted at the most passes it may take (it stops once its
    /// components have settled, which only the run can tell), in ``passes``,
    /// ``bytes_read`` and ``peak_memory``. ``bytes_read`` is the decoded size of the matrix tiles those
    /// passes read (fewer bytes are on disk, compressed; the cell and feature tables are
    /// not counted). ``peak_memory`` is the most ``collect()`` or ``sink_zarr()`` adds to
    /// the process's memory, what a ``memory_limit`` bounds: the blocks in flight in every
    /// streamed step, statistics and in-memory results, what the store writer gathers, and
    /// what the memory allocator keeps on top. With a limit of at least this those two run
    /// as without one; with less they work in smaller blocks, and refuse (``CP-E401``)
    /// when that is not enough. The estimate takes every block to be as full as the mean;
    /// a limit is checked against the store's fullest block, so where the first cells hold
    /// many more entries than the others it can ask for more than this. A terminal that
    /// returns data needs room for it too: ``result_memory`` is the most ``to_anndata()``
    /// takes to return the whole output. A step with several statistics passes
    /// (``pca``, ``highly_variable_genes`` with ``seurat_v3``) holds its input in
    /// memory and reads it from the store once (task 5.12; ``explain()`` says ``input
    /// held``): ``held_memory`` is what those inputs hold (part of ``peak_memory``) and
    /// ``passes_saved`` the passes over the store they save. Under a ``memory_limit``
    /// the input is held only if the plan still fits. An ``aggregate`` (task 6.19) adds
    /// the run of its input (the passes and bytes add up; the peak is the larger run's,
    /// with the sums held between), and the steps after it are priced at its upper
    /// bound of cells. Nothing is read.
    ///
    /// Parameters
    /// ----------
    /// threads : int or None, default=None
    ///     Estimate a run on this many threads without ``memory_limit`` (as
    ///     ``explain(threads=...)``); ``None`` for 2 blocks in flight of the store's
    ///     cell blocks, the same on every machine.
    ///
    /// Returns
    /// -------
    /// CostEstimate
    ///     A new dict with ``passes``, ``bytes_read``, ``peak_memory``, ``held_memory``
    ///     and ``result_memory`` (bytes, as ``int``), ``passes_saved`` and ``device`` (the
    ///     device ``on`` asks for, ``"cpu"`` without one; ``explain()`` shows each
    ///     step's). The memory is the CPU executor's on every device.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).estimate()  # doctest: +NORMALIZE_WHITESPACE
    /// {'passes': 1, 'bytes_read': 16428, 'peak_memory': 29006624, 'held_memory': 0,
    ///  'result_memory': 10001740, 'passes_saved': 0, 'device': 'cpu'}
    #[pyo3(signature = (*, threads = None))]
    #[gen_stub(override_return_type(type_repr = "CostEstimate", imports = ()))]
    fn estimate<'py>(
        &self,
        py: Python<'py>,
        threads: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = shown_options(py, "estimate", &self.plan, threads)?;
        // An aggregated atlas: its input's run, then this plan at its cell bound
        // (task 6.19).
        // As `collect()` runs it: into a store (issue #2). The path is never used.
        let sunk = self
            .plan
            .sink(crate::materialize::zarr(std::path::Path::new("estimate")))
            .map_err(|error| to_py_err(py, &error))?;
        let estimate = sunk.staged_estimate(options);
        let dict = PyDict::new(py);
        dict.set_item("passes", estimate.passes())?;
        dict.set_item("bytes_read", estimate.bytes_read())?;
        dict.set_item("peak_memory", estimate.process_memory())?;
        dict.set_item("held_memory", estimate.held_memory())?;
        dict.set_item(
            "result_memory",
            cytoplex_plan::Returned::AnnData.memory(&self.plan),
        )?;
        dict.set_item("passes_saved", estimate.passes_saved())?;
        dict.set_item("device", estimate.device().name())?;
        Ok(dict)
    }

    /// Run the plan and stream its output to nowhere (private: task 5.7's hook until
    /// the terminals of 7.2 and 7.3 return the data).
    ///
    /// Runs the plan as ``estimate()`` costs it (every optimizer rule, the output read
    /// whole), with one cell block in flight per thread, on the CPU executor, drops
    /// every block it streams and returns how many cell rows it streamed. The GIL is
    /// released while the plan computes, so other Python threads run. Ctrl-C (or any
    /// exception a signal handler raises) cancels the run: it stops at its next block, its threads
    /// end, and the exception is raised from here; the process stays usable.
    ///
    /// Parameters
    /// ----------
    /// threads : int or None, default=None
    ///     Threads that read and compute blocks, one cell block in flight per
    ///     thread (smaller blocks on more than 2, task 5.14); ``None`` for one per CPU core.
    ///     The result does not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread whenever the run
    ///     moved: cell rows computed and in the whole run, both summed over its
    ///     passes (each statistics pass, then the output's stream, computes every
    ///     cell). The last call has ``done == total``; a store without cells gets
    ///     none. An exception it raises cancels the run and is raised from here.
    ///
    /// Returns
    /// -------
    /// int
    ///     The cell rows the output streamed (the plan's cells).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: ``threads`` is below 1, or ``progress`` is not callable.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// KeyboardInterrupt
    ///     Ctrl-C while the plan computes; the run has stopped.
    ///
    /// Examples
    /// --------
    /// >>> calls = []
    /// >>> scan(store)._execute(threads=1, progress=lambda done, total: calls.append((done, total)))
    /// 2
    /// >>> calls[-1]
    /// (2, 2)
    #[pyo3(signature = (*, threads = None, progress = None))]
    fn _execute(
        &self,
        py: Python<'_>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        // A plan from its JSON may end in a sink, which the sink's method would have refused.
        if let Plan::Sink(sink) = &*self.plan {
            match sink.params() {
                cytoplex_plan::Sink::Zarr { .. } => self.plan.kept_modalities().map(|_| ()),
                cytoplex_plan::Sink::H5ad { .. } => self.plan.check_no_modalities("sink_h5ad"),
            }
            .map_err(|error| to_py_err(py, &error))?;
        }
        let run = terminal::run_arguments(
            py,
            "Atlas._execute",
            &self.plan,
            terminal::Limit::Checked(None),
            threads,
            progress.as_ref(),
            0,
        )?;
        run_plan(
            py,
            &run.physical,
            run.threads,
            progress.as_ref(),
            SinkMode::default(),
        )
    }

    /// The plan, one node per line, from the last step down to the scan.
    fn __str__(&self) -> String {
        self.plan.to_string()
    }

    /// What the atlas holds, as an indented tree: sizes (``≤`` when only the data can tell,
    /// after a filter), columns, layers, embeddings, graphs and the steps. What a step has
    /// yet to compute is marked ``planned``. Nothing is read or computed.
    fn __repr__(&self) -> String {
        self.plan.display_text()
    }

    /// The same tree with the groups and the ID columns in color, which Jupyter shows for
    /// an atlas at the end of a cell.
    fn _repr_html_(&self) -> String {
        self.plan.display_html()
    }
}

// The overloads the Rust signatures above cannot say (task 7.6): `pyo3-stub-gen` writes
// these beside the generated `filter`, `resolve` and `explain`, all as `@overload`. A
// `CellExpr` predicate filters cells, a `FeatureExpr` features, a `ColExpr` either;
// `resolve` keeps the axis and dtype kind; `explain(format="json")` returns a dict.
pyo3_stub_gen::inventory::submit! {
    gen_methods_from_python! {
        r#"
        import builtins
        import typing

        class Atlas:
            @typing.overload
            def filter(
                self,
                predicate: _CellExprBoolean,
                /,
                axis: typing.Literal["cells", 0] | None = None,
            ) -> Atlas: ...
            @typing.overload
            def filter(
                self,
                predicate: _ColExprBoolean,
                /,
                axis: typing.Literal["cells", "features", 0, 1] | None = None,
            ) -> Atlas: ...
            @typing.overload
            def resolve(
                self,
                expression: CellExpr[_D],
                /,
                axis: typing.Literal["cells", 0] | None = None,
            ) -> CellExpr[_D]: ...
            @typing.overload
            def resolve(
                self, expression: ColExpr[_D], /, axis: typing.Literal["cells", 0]
            ) -> CellExpr[_D]: ...
            @typing.overload
            def resolve(
                self, expression: ColExpr[_D], /, axis: typing.Literal["features", 1]
            ) -> FeatureExpr[_D]: ...
            @typing.overload
            def resolve(
                self, expression: ColExpr[_D], /, axis: None = None
            ) -> CellExpr[_D] | FeatureExpr[_D]: ...
            @typing.overload
            def explain(
                self, *, format: typing.Literal["json"], threads: builtins.int | None = None
            ) -> Explanation: ...
        "#
    }
}

/// `CP-E215`: `with_cells()`/`with_features()` without a column.
/// A column of a cell result: a name (`col(name)` on the cells, the column named as
/// written), a `CellExpr` or a `ColExpr` (named by its text). `CP-E205` for anything else.
fn cell_expression(
    py: Python<'_>,
    function: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<(String, CellExpr)> {
    if let Ok(name) = value.cast::<PyString>() {
        let name = name.to_cow()?.into_owned();
        let expression = CellExpr::col(&name).map_err(|error| to_py_err(py, &error))?;
        return Ok((name, expression));
    }
    if let Some(expression) = AnyExpr::cell(value) {
        return Ok((expression.to_string(), expression));
    }
    let error = wrong_type(function, "a name (str) or a CellExpr", value);
    Err(to_py_err(py, &error))
}

/// `values` as a new Python `polars.Series` of dtype `String` named `name`.
fn string_series<'py>(
    py: Python<'py>,
    name: &str,
    values: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let polars = py.import("polars")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", polars.getattr("String")?)?;
    polars.call_method("Series", (name, values), Some(&kwargs))
}

fn no_columns(method: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: method.to_owned(),
        parameter: "columns".to_owned(),
        value: "{}".to_owned(),
        problem: "no column is given".to_owned(),
        accepted: format!("one or more name=expression pairs, such as {method}(n=...)"),
    }
}

/// Whether the `by=` argument of `function` says symbols (`"symbol"`) or IDs (`"id"`);
/// anything else is `CP-E214`.
fn by_symbol(py: Python<'_>, function: &str, by: &str) -> PyResult<bool> {
    match by {
        "id" => Ok(false),
        "symbol" => Ok(true),
        _ => {
            let error = CytoplexError::InvalidChoice {
                function: function.to_owned(),
                parameter: "by".to_owned(),
                value: PyString::new(py, by).repr()?.to_string(),
                accepted: vec!["id".to_owned(), "symbol".to_owned()],
            };
            Err(to_py_err(py, &error))
        }
    }
}

/// `CP-E205`: `operation` needs `accepted` and got `value`, a Python object of another
/// type.
pub(crate) fn wrong_type(
    operation: &str,
    accepted: &str,
    value: &Bound<'_, PyAny>,
) -> CytoplexError {
    let type_name = value
        .get_type()
        .name()
        .map_or_else(|_| "object".to_owned(), |name| name.to_string());
    let article = if type_name.starts_with(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']) {
        "an"
    } else {
        "a"
    };
    CytoplexError::ExpressionOperand {
        operation: operation.to_owned(),
        accepted: accepted.to_owned(),
        got: format!("{article} {type_name}"),
        operand: value
            .repr()
            .map_or_else(|_| format!("<{type_name}>"), |text| text.to_string()),
    }
}

/// Read a plan from the JSON text that ``Atlas.to_json`` wrote.
///
/// The plan is rebuilt step by step with the same checks as when it was first built,
/// against the store snapshot the text holds (schema, feature IDs and symbols). No store
/// is opened or read; the store is checked when the plan runs.
///
/// Parameters
/// ----------
/// text : str
///     A plan JSON, as ``Atlas.to_json`` writes it.
///
/// Returns
/// -------
/// Atlas
///     A new plan, equal to the one that wrote ``text``.
///
/// Raises
/// ------
/// PlanError
///     ``CP-E217``: ``text`` is not JSON, not a plan JSON, or breaks its format (the
///     message names the line and column, or the node).
///     ``CP-E218``: the text has a ``version`` this cytoplex does not read.
/// CytoplexError
///     Any error a plan method raises for its arguments, when the text was edited
///     into a plan that does not build (such as ``CP-E109`` for a missing layer).
///
/// Examples
/// --------
/// >>> text = (
/// ...     '{"format":"cytoplex-plan","version":2,"nodes":[{"id":0,"input":null,"step":'
/// ...     '{"method":"scan","source":"pbmc.cpx","schema":{"n_cells":2,"n_features":1,'
/// ...     '"tiling":{"cell_block_size":4096,"feature_block_size":1024},'
/// ...     '"cells":{"columns":[{"name":"cell_id","dtype":"String"}]},'
/// ...     '"features":{"columns":[{"name":"feature_id","dtype":"String"}]},'
/// ...     '"layers":[{"name":"counts","dtype":"uint32","nnz":2}],'
/// ...     '"embeddings":[],"graphs":[]},"feature_ids":["CD3E"],"symbols":null}}]}'
/// ... )
/// >>> print(from_json(text))
/// SCAN "pbmc.cpx" (2 cells x 1 features)
/// >>> from_json('{"format":"cytoplex-plan","version":1,"nodes":[]}')
/// Traceback (most recent call last):
///     ...
/// cytoplex.errors.PlanError: CP-E218: the plan JSON has version 1, but this cytoplex reads only version 2...
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (text, /))]
pub fn from_json(py: Python<'_>, text: &str) -> PyResult<Atlas> {
    py.detach(|| Plan::from_json(text))
        .map(|plan| Atlas {
            plan,
            collected: None,
        })
        .map_err(|error| to_py_err(py, &error))
}

/// Open the cytoplex store or AnnData (``.h5ad``, ``.zarr``) at ``store`` as a lazy plan.
///
/// Reads the store's ``schema.json`` and its feature IDs (and gene symbols, when the
/// feature table has a ``symbol`` column), so names can be resolved and checked when the
/// plan is built (R6). Reads no matrix tile and no other column (R1). Every method of the
/// returned ``Atlas`` builds a new plan on top of this one (R2). Names are read from
/// the layer the store records (``Atlas.default_layer``), if any, until a step writes one;
/// steps still need ``layer=`` or ``with_default_layer``.
///
/// An ``.h5ad`` file, or the Zarr folder ``AnnData.write_zarr`` writes, is read in
/// place, with no store written: every step and terminal gives what it gives on the store
/// ``convert`` writes for it with the same ``layer``, ``raw_layer``, ``on_duplicate_ids`` and
/// ``symbol``. ``obs`` and ``var`` are read and checked by the scan; matrices only by a
/// run, one block of cells at a time. Scan the file to work
/// with it once or twice; ``convert`` it to work with it often, on few features, or from a
/// matrix stored by feature (see Notes).
///
/// Parameters
/// ----------
/// store : str or os.PathLike[str]
///     Path of a local cytoplex store, as ``convert`` writes it, or of a local
///     ``.h5ad`` file (told by its name's ending) or Zarr folder (v2 or v3, told by its
///     content, whatever its name) written by anndata >= 0.8.
/// layer : str, optional
///     For an ``.h5ad`` file or AnnData ``.zarr`` folder only: the layer name of ``X``, as
///     in ``convert``. Default: the name ``sink_h5ad`` or ``to_anndata`` recorded in it, else
///     ``"counts"``. The file's ``layers`` keep their own names.
/// raw_layer : str, optional
///     As ``layer``, for an AnnData only: the layer name of ``raw.X``, as in ``convert``. Files
///     with a normalized ``X``, such as CELLxGENE's, keep the counts there:
///     ``layer="lognorm", raw_layer="counts"``. ``raw`` must have the features of ``X`` in
///     the same order. Default: ``raw`` is not read.
/// on_duplicate_ids : {"error", "suffix"}, optional
///     As ``layer``, for an AnnData only: what happens to repeated cell or feature IDs, as in
///     ``convert``. ``"error"`` (the default) refuses the file; ``"suffix"`` appends
///     ``-1``, ``-2``, ... to later occurrences. The file itself is never changed.
/// symbol : str, optional
///     As ``layer``, for an AnnData only: the feature column (``var``) that holds the gene
///     symbols, such as ``"feature_name"`` in CELLxGENE files, as in ``convert``. A copy of it
///     is the ``symbol`` column, which ``by="symbol"`` reads. Default: the file's own
///     ``symbol`` column, if any.
///
/// Returns
/// -------
/// Atlas
///     A new plan with one ``SCAN`` step. Nothing of the matrix is read or copied. Of a store
///     with several modalities it is the joint level, which has their shared cells and no
///     matrix: take one with ``modality(name)``, or scan it by its path,
///     ``"<store>/modalities/<name>"``.
///
/// Raises
/// ------
/// CorruptStoreError
///     ``CP-E116``: ``store`` does not exist or is not a cytoplex store.
///     ``CP-E113``, ``CP-E122``: its feature table or ``schema.json`` breaks the format.
///     ``CP-E127``: the store was replaced while it was read.
/// FormatVersionError
///     ``CP-E115``: the store has a ``format_version`` this cytoplex does not read.
/// StoreIOError
///     ``CP-E110``: a file of the store, or the AnnData, cannot be read.
/// PlanError
///     ``CP-E215``: ``layer``, ``raw_layer``, ``on_duplicate_ids`` or ``symbol`` given for a
///     cytoplex store.
/// DuplicateIdError
///     ``CP-E101``: repeated IDs in an AnnData, with ``on_duplicate_ids="error"``.
/// InputFileError
///     ``CP-E120``: an AnnData with an encoding, dtype or Zarr codec that cannot be read, or
///     a matrix stored by feature (``csc_matrix``), a MuData (``.h5mu``), which only
///     ``convert`` reads, or a ``raw_layer`` for a file whose
///     ``raw`` is missing or has other features than ``X``. ``CP-E121``: invalid content.
/// StoreInputError
///     ``CP-E102``/``CP-E103`` for a bad layer name (an ``.h5ad`` file that already has a
///     layer with the name of ``X``, such as ``counts``, needs another ``layer``, such as
///     ``layer="X"``), ``CP-E104`` for a
///     bad ``on_duplicate_ids``, ``CP-E111``/``CP-E112`` for null IDs or bad columns (a
///     ``symbol`` that is missing, not text, or beside a ``symbol`` column too).
///
/// Notes
/// -----
/// The atlas belongs to the store that was at the path when it was scanned. Once another one
/// is written there, every read of this atlas, also in the middle of a run, is refused
/// (``CP-E127``): scan it again. A plan loaded with ``from_json`` belongs to the store it reads
/// first.
///
/// For an ``.h5ad`` file or AnnData ``.zarr`` folder:
///
/// - The plan remembers the file's length and modification time, in ``to_json()`` too. A
///   run on a file edited or replaced since the scan is refused (``CP-E127``): scan it
///   again. A copy of the file has another modification time; moving it keeps the time.
/// - ``obsm``, ``varm`` and ``obsp`` are its embeddings and graphs, as ``convert`` imports them,
///   read when a step or a result needs them. What an atlas cannot hold is left out and named in
///   one ``UserWarning``. ``uns`` is not read (but for the name of ``X``), and ``raw`` only with
///   ``raw_layer``.
/// - A layer's ``nnz`` in ``schema()`` is the number of entries the file stores: an upper
///   bound if it holds zeros or repeated entries, and cells x features for a dense matrix.
///   Values and results are those of the converted store; only estimates based on
///   ``nnz`` are higher.
/// - A store has its entries split by blocks of features; a file does not, so a plan on few
///   features still reads whole cells.
/// - Of a ``.zarr`` folder the plan remembers the root's metadata files, which every
///   ``write_zarr`` replaces: an array changed in place inside the folder is not noticed.
///   Blosc, Zstandard, gzip and zlib arrays are read, and v3 shards. Another codec is
///   ``CP-E120``, naming it and the array. Chunks are decoded whole, so ones of millions of
///   values take that much memory on each thread.
/// - In a file, matrices compressed by gzip or LZF are decoded on all threads. Dense matrices,
///   other filters and big-endian values are read by the HDF5 library, one read at a
///   time.
/// - A file anndata wrote with ``compression=hdf5plugin.FILTERS["zstd"]`` cannot be read
///   (``CP-E120``), as by ``convert``: its tables are zstd too, which cytoplex's HDF5
///   library lacks. Save it with ``compression="gzip"`` or ``"lzf"``. zstd on the
///   matrices alone is read.
///
/// Examples
/// --------
/// >>> import tempfile
/// >>> from pathlib import Path
/// >>> folder = Path(tempfile.mkdtemp())
/// >>> _ = (folder / "matrix.mtx").write_text(
/// ...     "%%MatrixMarket matrix coordinate integer general\n3 2 3\n"
/// ...     "1 1 5\n3 1 1\n2 2 7\n"
/// ... )
/// >>> _ = (folder / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
/// >>> _ = (folder / "features.tsv").write_text(
/// ...     "ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\n"
/// ...     "ENSG03\tMS4A1\tGene Expression\n"
/// ... )
/// >>> convert(folder, folder / "pbmc.cpx")
/// >>> atlas = scan(folder / "pbmc.cpx")
/// >>> print(atlas)
/// SCAN "..." (2 cells x 3 features)
/// >>> atlas.with_default_layer("counts").sink_h5ad(folder / "pbmc.h5ad")
/// >>> print(scan(folder / "pbmc.h5ad", layer="umis"))
/// SCAN "..." (2 cells x 3 features)
/// >>> scan(folder / "missing.cpx")
/// Traceback (most recent call last):
///     ...
/// cytoplex.errors.CorruptStoreError: CP-E116: ...
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (store, /, *, layer=None, raw_layer=None, on_duplicate_ids=None, symbol=None))]
pub fn scan(
    py: Python<'_>,
    store: PathBuf,
    layer: Option<String>,
    raw_layer: Option<String>,
    #[gen_stub(override_type(type_repr = "typing.Literal['error', 'suffix'] | None", imports = ("typing",)))]
    on_duplicate_ids: Option<&str>,
    symbol: Option<String>,
) -> PyResult<Atlas> {
    // Before the arguments, whose errors would send its reader the wrong way.
    cytoplex_store::refuse_mudata(&store).map_err(|error| to_py_err(py, &error))?;
    let source = if cytoplex_store::is_anndata(&store) {
        let mut options = H5adScan::default();
        let named = layer.is_some();
        if let Some(layer) = layer {
            options.layer = layer;
        }
        if let Some(value) = on_duplicate_ids {
            options.on_duplicate_ids =
                OnDuplicateIds::parse(value).map_err(|error| to_py_err(py, &error))?;
        }
        options.raw_layer = raw_layer;
        options.symbol = symbol;
        AtlasSource::scan_h5ad(store, options)
            .and_then(|source| {
                if named {
                    Ok(source)
                } else {
                    source.with_recorded_x_layer()
                }
            })
            .map_err(|error| to_py_err(py, &error))?
    } else {
        // A store's layers have their names and its IDs are unique: refused, so the
        // argument is never silently without effect (decided by the user, Dec 14, 2026).
        let given = [
            ("layer", layer.as_deref()),
            ("raw_layer", raw_layer.as_deref()),
            ("on_duplicate_ids", on_duplicate_ids),
            ("symbol", symbol.as_deref()),
        ];
        for (parameter, value) in given {
            if let Some(value) = value {
                let error = terminal::invalid(
                    "scan",
                    parameter,
                    format!("{value:?}"),
                    "it says how an .h5ad file or AnnData .zarr folder is read, and this is neither",
                    "nothing for a cytoplex store, or the path of an .h5ad file or AnnData .zarr folder as store and a value",
                );
                return Err(to_py_err(py, &error));
            }
        }
        AtlasSource::scan_store(store).map_err(|error| to_py_err(py, &error))?
    };
    let plan = open_source(py, &source)?;
    let left_out = py
        .detach(|| source.left_out())
        .map_err(|error| to_py_err(py, &error))?;
    crate::convert::warn_left_out(py, &source.path().display().to_string(), &left_out, 1)?;
    Ok(Atlas {
        plan,
        collected: None,
    })
}

/// The `Atlas` that `scan` gives for the cytoplex store at `store` (`from_anndata`).
pub(crate) fn scan_store(py: Python<'_>, store: PathBuf) -> PyResult<Atlas> {
    Ok(Atlas {
        plan: open_plan(py, store)?,
        collected: None,
    })
}

/// The root plan of the store at `store` (`scan`).
pub(crate) fn open_plan(py: Python<'_>, store: PathBuf) -> PyResult<Arc<Plan>> {
    let source = AtlasSource::scan_store(store).map_err(|error| to_py_err(py, &error))?;
    open_source(py, &source)
}

/// The root plan of `source`: its schema, feature IDs and symbols.
pub(crate) fn open_source(py: Python<'_>, source: &AtlasSource) -> PyResult<Arc<Plan>> {
    let (schema, feature_ids) = py
        .detach(|| {
            let schema = source.schema()?;
            let feature_ids = source.ids(cytoplex_store::TableAxis::Features, schema.n_features)?;
            let mut feature_ids = FeatureIds::new(feature_ids);
            // Symbols for `by='symbol'` (task 3.9): read only when the feature table has a
            // string `symbol` column; otherwise the resolver says why there are none.
            let has_symbols = schema.features.columns.iter().any(|column| {
                column.name == cytoplex_core::SYMBOL_COLUMN
                    && matches!(column.dtype, cytoplex_core::ColumnDtype::Enum { .. })
            });
            if has_symbols {
                feature_ids = feature_ids.with_symbols(source.symbols(schema.n_features)?);
            }
            Ok::<_, cytoplex_error::CytoplexError>((schema, feature_ids))
        })
        .map_err(|error| to_py_err(py, &error))?;
    let path = source.path().display().to_string();
    Ok(match source.scanned() {
        Some(stamp) => Plan::scan_version(path, schema, feature_ids, stamp),
        None => Plan::scan_h5ad(path, schema, feature_ids, source.h5ad().cloned()),
    })
}

/// The physical options `explain` and `estimate` show for `plan` (task 5.14): those
/// of a run on `threads` threads without a memory limit, or for `None` the default (2
/// cell blocks in flight, the store's blocks), which does not depend on the machine;
/// placed among the devices a run would be (task 9.1, [`terminal::devices_for`]).
fn shown_options(
    py: Python<'_>,
    function: &str,
    plan: &Plan,
    threads: Option<&Bound<'_, PyAny>>,
) -> PyResult<PhysicalOptions> {
    let options = match threads {
        None => PhysicalOptions::default(),
        Some(_) => PhysicalOptions::for_threads(terminal::threads(py, function, threads)?),
    };
    Ok(PhysicalOptions {
        devices: terminal::devices_for(plan),
        ..options
    })
}
