//! cytoplex-algo: single-cell algorithms on top of the executor.
//!
//! Does: QC metrics, normalization, HVG, scaling, PCA, nearest neighbours,
//! connectivities, Leiden/Louvain, UMAP layout and differential expression.
//! Does not: storage, planning or Python bindings.
//!
//! So far: per-cell QC metrics computed on each block (task 6.1). They live in
//! cytoplex-exec since task 5.8 (the executor computes them inside its stream, and this
//! crate depends on the executor), re-exported here unchanged. Differential
//! expression (task 6.10, [`rank_genes_groups`]): Welch's t-test and Wilcoxon's
//! rank-sum test per group, folded from a plan's output stream into one Polars frame.
//! Pseudobulk differential expression (task 6.20, [`deseq2`]): edgeR's `filterByExpr`
//! and DESeq2's negative-binomial Wald test (as PyDESeq2) on aggregated samples. The
//! connections between groups of cells in a cell graph (issue #44, [`paga()`]), as scanpy's.
//! Differential abundance (issue #93, [`Propeller`]): the shares of groups of cells per
//! sample between conditions, as speckle's.
//! The features that change along a numeric cell column (issue #91, [`ExpressionTrend`]): a
//! spline fitted to each and an F-test, as R's `lm` and `anova`.
//! Gene set enrichment of the tables above (issue #92): [`over_representation()`] of the
//! genes selected and [`gsea()`] of the ranked ones.
#![forbid(unsafe_code)]

mod deseq2;
mod deseq2_dispersions;
mod deseq2_fit;
mod deseq2_glm;
mod deseq2_prior;
mod deseq2_wald;
mod distributions;
mod filter_by_expression;
mod gene_sets;
mod group_labels;
mod gsea;
mod lbfgsb_1d;
mod moderated_variance;
mod natural_spline;
mod over_representation;
mod paga;
mod propeller;
mod rank_genes;
mod rank_genes_moments;
mod rank_genes_wilcoxon;
mod trend;

pub use cytoplex_exec::{CellQc, FeatureSet, QcValues};
pub use deseq2::{DESEQ2_COLUMNS, Deseq2, deseq2};
pub use filter_by_expression::FilterByExpression;
pub use gene_sets::{Enriched, GeneSetRows, GeneSetSizes, TestedGenes};
pub use gsea::{GSEA_COLUMNS, Gsea, gsea};
pub use over_representation::{OVER_REPRESENTATION_COLUMNS, over_representation};
pub use paga::{PAGA_COLUMNS, paga};
pub use propeller::{PROPELLER_ALL_COLUMNS, PROPELLER_COLUMNS, Propeller, ShareTransform};
pub use rank_genes::{
    DEFAULT_MAX_RANK_VALUES, DifferentialTest, PValueCorrection, RANK_GENES_COLUMNS,
    RANK_GENES_FRACTION_COLUMNS, RankGenesGroups, rank_genes_groups,
};
pub use trend::{ExpressionTrend, TREND_COLUMNS, TrendDesign};
