//! cytoplex-core: the data model checked at plan build time.
//!
//! Does: schema types, typed `CellExpr` / `FeatureExpr` expressions and the feature
//! name resolver. The read-only handles (task 3.6) hold a plan, so they live in
//! cytoplex-plan.
//! Does not: read matrix data or execute plans.
//!
//! So far: [`AtlasSchema`], the typed contents of a store's `schema.json` (task 3.1);
//! the typed expressions [`CellExpr`] and [`FeatureExpr`] with their [`ExprDtype`] and
//! [`Source`] tag, lowered to Polars when they read metadata only (task 3.3); the
//! parsed [`ColName`] of `col(...)` (task 3.4); the [`Resolver`] that checks every
//! name against a plan's schema and [`FeatureIds`] and stores it in full (task 3.5); the
//! missing-value rules of R9 (task 3.7): null tests on expressions ([`NullTest`]) and
//! the [`RemovedFeatures`] a resolver refuses to read (`CP-E203`). The format's name rules
//! ([`member_name_problem`], [`column_name_problem`]), shared by store and plan (task 4.2). The JSON form of an expression, [`ExprJson`]
//! (task 4.3, for the plan JSON). Per-cell QC metrics as expression leaves, [`QcMetric`]
//! (task 6.1). How a plan reads an `.h5ad` file it scans, [`H5adScan`] (task 2.10).
//! Close-match suggestions for unknown names, [`suggest`] (task 8.2).
#![forbid(unsafe_code)]

mod col_name;
mod expr;
mod expr_dtype;
mod expr_json;
mod expr_labels;
mod expr_polars;
mod expr_source;
mod feature_ids;
mod feature_qc_metric;
mod h5ad_scan;
mod member_name;
mod outlier;
mod qc_metric;
mod removed_features;
mod resolve;
mod schema;
mod schema_column;
mod schema_images;
mod suggest;

pub use col_name::ColName;
pub use expr::{
    AnyAxis, BinaryOp, CellAxis, CellExpr, ColExpr, Expr, ExprAxis, ExprNode, ExprSide,
    FeatureAxis, FeatureExpr, Literal, MAX_EXPR_DEPTH, NullTest, Operand, StrFunction, mixed_axes,
};
pub use expr_dtype::ExprDtype;
pub use expr_json::{ColBy, ExprEntry, ExprJson, MAX_EXPANDED_NODES, Operator, QcMetricName};
pub use expr_labels::replaced_label;
pub use expr_source::Source;
pub use feature_ids::FeatureIds;
pub use feature_qc_metric::FeatureQcMetric;
pub use h5ad_scan::{FileStamp, H5adScan, OnDuplicateIds};
pub use member_name::{MAX_MEMBER_NAME_BYTES, column_name_problem, member_name_problem};
pub use outlier::{Outlier, OutlierLimits, OutlierSide, holds_outlier};
pub use qc_metric::QcMetric;
pub use removed_features::RemovedFeatures;
pub use resolve::{META_PREFIX, Resolver, SYMBOL_COLUMN};
pub use schema::{
    AtlasSchema, Axis, DEFAULT_CELL_BLOCK_SIZE, DEFAULT_FEATURE_BLOCK_SIZE, EmbeddingSchema,
    FloatDtype, GraphSchema, LayerDtype, LayerSchema, ModalityEntry, TableSchema, Tiling,
};
pub use schema_column::{ColumnDtype, ColumnSchema, Lineage};
pub use schema_images::{
    ImageDtype, ImageLibrarySchema, ImageSchema, MAX_IMAGE_SIDE, MAX_IMAGE_VALUES,
    MAX_LIBRARY_NAME_BYTES, image_shape_problem, images_problem, library_name_problem,
};
pub use suggest::{MAX_SUGGESTIONS, MIN_SIMILARITY, closest, similarity, suggest};
