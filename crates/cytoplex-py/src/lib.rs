//! cytoplex-py: the Python bindings.
//!
//! Does: convert Python arguments, call the Rust crates, return Python objects.
//! Does not: hold any logic of its own. Python imports this as `cytoplex._cytoplex`.
#![forbid(unsafe_code)]

use pyo3::prelude::*;

pub mod ambient_profile;
pub mod atlas;
pub mod batches;
pub mod chain;
pub mod concat;
pub mod convert;
pub mod data_access;
pub mod deseq2;
pub mod differential_abundance;
pub mod differential_expression_along;
pub mod dsb;
pub mod enrichment;
pub mod errors;
pub mod expr;
pub mod from_anndata;
pub mod gene_network;
pub mod handles;
pub mod handoff;
pub mod images;
pub mod join_frame;
pub mod lazy_source;
pub mod lazy_table;
pub mod materialize;
pub mod pack;
pub mod paga;
pub mod pca_features;
pub mod plan_validate;
pub mod qc;
pub mod rank_genes;
pub mod run;
pub mod shuffled_batches;
pub mod sink_h5ad;
pub mod sink_h5mu;
pub mod sink_modalities;
pub mod stage;
pub mod stage_collect;
pub mod terminal;
pub mod to_anndata;

/// The package version, taken from the workspace `Cargo.toml` (the single source).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// Stub entries no `#[gen_stub_*]` annotation makes (task 7.6): the version, and the
// expression classes written by hand in `crates/cytoplex-py/stubs/expressions.pyi`, so the
// stub's `__all__` lists every public name of the module.
pyo3_stub_gen::module_variable!("cytoplex._cytoplex", "__version__", &str);
pyo3_stub_gen::export_verbatim!("cytoplex._cytoplex", "CellExpr");
pyo3_stub_gen::export_verbatim!("cytoplex._cytoplex", "FeatureExpr");
pyo3_stub_gen::export_verbatim!("cytoplex._cytoplex", "CellStringNamespace");
pyo3_stub_gen::export_verbatim!("cytoplex._cytoplex", "FeatureStringNamespace");

/// The compiled extension module, imported by Python as `cytoplex._cytoplex`.
#[pymodule]
fn _cytoplex(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", VERSION)?;
    module.add_class::<atlas::Atlas>()?;
    module.add_function(wrap_pyfunction!(atlas::scan, module)?)?;
    module.add_function(wrap_pyfunction!(atlas::from_json, module)?)?;
    module.add_function(wrap_pyfunction!(plan_validate::validate_plan, module)?)?;
    module.add_function(wrap_pyfunction!(plan_validate::plan_json_schema, module)?)?;
    module.add_class::<handles::PyTable>()?;
    module.add_class::<handles::PyMatrix>()?;
    module.add_class::<handles::PyEmbedding>()?;
    module.add_class::<handles::PyGraph>()?;
    module.add_class::<images::PyTissueImage>()?;
    module.add_class::<expr::PyCellExpr>()?;
    module.add_class::<expr::PyFeatureExpr>()?;
    module.add_class::<expr::PyColExpr>()?;
    module.add_class::<expr::PyCellStringNamespace>()?;
    module.add_class::<expr::PyFeatureStringNamespace>()?;
    module.add_class::<expr::PyColStringNamespace>()?;
    module.add_function(wrap_pyfunction!(expr::cell_column, module)?)?;
    module.add_function(wrap_pyfunction!(expr::feature_column, module)?)?;
    module.add_function(wrap_pyfunction!(expr::cell_col, module)?)?;
    module.add_function(wrap_pyfunction!(expr::feature_col, module)?)?;
    module.add_function(wrap_pyfunction!(expr::col, module)?)?;
    module.add_function(wrap_pyfunction!(expr::cell_embedding, module)?)?;
    module.add_function(wrap_pyfunction!(expr::feature_embedding, module)?)?;
    module.add_function(wrap_pyfunction!(qc::total_counts, module)?)?;
    module.add_function(wrap_pyfunction!(qc::features_detected, module)?)?;
    module.add_function(wrap_pyfunction!(qc::total_counts_in, module)?)?;
    module.add_function(wrap_pyfunction!(qc::percent_counts_in, module)?)?;
    module.add_function(wrap_pyfunction!(
        qc::percent_counts_in_top_features,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(qc::is_outlier, module)?)?;
    module.add_function(wrap_pyfunction!(qc::cells_detected, module)?)?;
    module.add_function(wrap_pyfunction!(qc::feature_total_counts, module)?)?;
    module.add_function(wrap_pyfunction!(qc::feature_mean_counts, module)?)?;
    module.add_function(wrap_pyfunction!(qc::percent_dropout, module)?)?;
    module.add_function(wrap_pyfunction!(convert::convert, module)?)?;
    module.add_function(wrap_pyfunction!(pack::pack, module)?)?;
    module.add_function(wrap_pyfunction!(pack::unpack, module)?)?;
    module.add_function(wrap_pyfunction!(from_anndata::from_anndata, module)?)?;
    module.add_function(wrap_pyfunction!(concat::concat, module)?)?;
    module.add_function(wrap_pyfunction!(enrichment::over_representation, module)?)?;
    module.add_function(wrap_pyfunction!(enrichment::gsea, module)?)?;
    module.add_function(wrap_pyfunction!(sink_h5ad::sink_h5ad, module)?)?;
    module.add_function(wrap_pyfunction!(sink_modalities::sink_modalities, module)?)?;
    module.add_function(wrap_pyfunction!(errors::raise_error_example, module)?)?;
    module.add_function(wrap_pyfunction!(errors::error_example_text, module)?)?;
    module.add_function(wrap_pyfunction!(handoff::handoff_example, module)?)?;
    Ok(())
}

/// What `pyo3-stub-gen` gathered from the `#[gen_stub_*]` annotations, read by the
/// `stub_gen` binary that writes `python/cytoplex/_cytoplex.pyi` (task 7.6). It must live in this
/// crate: the annotations register through `inventory` in the library.
///
/// # Errors
///
/// When the repository's `pyproject.toml` cannot be read or parsed.
pub fn stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    pyo3_stub_gen::StubInfo::from_pyproject_toml(root.join("pyproject.toml"))
}

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_matches_workspace() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!VERSION.is_empty());
    }
}
