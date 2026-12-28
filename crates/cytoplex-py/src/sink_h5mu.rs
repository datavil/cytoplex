//! `Atlas.sink_h5mu` (issue 59): a store with modalities, and the steps on its joint level, as
//! one MuData file.
//!
//! Does: check the plan, the target, the names and the limit before anything runs; then run a
//! scan of each modality into its part of one [`H5muWriter`], one after another, so the peak
//! memory is that of the largest, and the joint plan last, which finishes the file and puts it
//! at its path. The limit is shared between the runs as `sink_modalities` shares it ([`Call`]).
//! Does not: change the modalities, or write the members of an AnnData itself: each run is one of
//! `sink_h5ad` into a group of the file. The docstring is on `Atlas` (`atlas.rs`).

use std::path::Path;
use std::sync::Arc;

use cytoplex_core::AtlasSchema;
use cytoplex_error::CytoplexError;
use cytoplex_exec::{check_sink_target, scan_source};
use cytoplex_plan::{Output, Plan, Sink};
use cytoplex_store::H5muWriter;
use pyo3::prelude::*;
use pyo3::types::{PyMapping, PyString};

use crate::atlas::open_source;
use crate::data_access::RunArgs;
use crate::errors::to_py_err;
use crate::run::run_with;
use crate::sink_modalities::Call;
use crate::terminal;

const FUNCTION: &str = "sink_h5mu";

/// Bytes that linking the parts takes per cell or feature ID it holds: the text read back, a
/// copy, and its place in a table to look it up.
const LINK_ID_BYTES: u64 = 120;

/// Write `plan`, on the joint level of a store with modalities, and those modalities to `path`.
#[allow(clippy::too_many_arguments)]
pub fn sink_h5mu(
    py: Python<'_>,
    plan: &Arc<Plan>,
    path: &Path,
    layer: Option<&Bound<'_, PyAny>>,
    overwrite: bool,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let raise = |error: CytoplexError| to_py_err(py, &error);
    let target = Sink::H5ad {
        path: path.display().to_string(),
    };
    let scan = plan.check_h5mu(target.path()).map_err(raise)?;
    let names = scan.schema().modality_names();
    let layers = x_layers(plan, &names, layer)?;
    let thread_count = terminal::threads(py, FUNCTION, threads)?;
    terminal::check_progress(py, FUNCTION, progress)?;
    let limit = terminal::memory_limit(py, FUNCTION, memory_limit)?;
    let joint = plan.sink(target.clone()).map_err(raise)?;
    py.detach(|| check_sink_target(&joint, overwrite))
        .map_err(raise)?;
    if let Some(error) = terminal::device_error(&Output::all(&joint), thread_count) {
        return Err(raise(error));
    }

    let store = scan_source(scan);
    let mut modalities = Vec::with_capacity(names.len());
    for (name, layer) in names.iter().zip(&layers) {
        let source = py
            .detach(|| {
                store.check_schema(scan.schema())?;
                store.modality(name)
            })
            .map_err(raise)?;
        let mut modality = open_source(py, &source)?;
        if let Some(layer) = layer {
            modality = modality.with_default_layer(layer).map_err(raise)?;
        }
        modalities.push(modality);
    }

    let linked = link_bytes(plan.schema(), &modalities);
    let mut call = Call::new(
        py,
        FUNCTION,
        RunArgs {
            memory_limit: None,
            threads,
            progress,
        },
        thread_count,
        limit,
    );
    let mut sinks = Vec::with_capacity(modalities.len() + 1);
    for modality in &modalities {
        sinks.push((modality.sink(target.clone()).map_err(raise)?, 0));
    }
    sinks.push((joint, linked));
    call.expect_sinks(&sinks)?;

    let mut file = py
        .detach(|| {
            let file = H5muWriter::create(path, &names, overwrite)?;
            file.check_names(None, plan.schema())?;
            for (name, modality) in names.iter().zip(&modalities) {
                file.check_names(Some(name), modality.schema())?;
            }
            Ok(file)
        })
        .map_err(raise)?;
    for (name, modality) in names.iter().zip(&modalities) {
        let run = call.prepare(modality, target.clone(), 0)?;
        let name = name.clone();
        file = run_with(
            py,
            &run.physical,
            run.threads,
            progress,
            move |pipeline, options| {
                pipeline.sink_h5mu_modality(options, &mut file, &name)?;
                Ok(file)
            },
        )?;
    }
    let run = call.prepare(plan, target, linked)?;
    run_with(
        py,
        &run.physical,
        run.threads,
        progress,
        move |pipeline, options| pipeline.sink_h5mu(options, file),
    )
    .map(|_| ())
}

/// The layer that `layer` names as `X` of each of the modalities `names`; `None` for the
/// modality's own default layer.
///
/// # Errors
/// `CP-E215` for anything but a string or a mapping of strings; `CP-E132` for a name in the
/// mapping that is no modality.
fn x_layers(
    plan: &Plan,
    names: &[String],
    layer: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<Option<String>>> {
    let Some(layer) = layer else {
        return Ok(vec![None; names.len()]);
    };
    let py = layer.py();
    if let Ok(name) = layer.cast::<PyString>() {
        return Ok(vec![Some(name.to_cow()?.into_owned()); names.len()]);
    }
    let refused = |value: &Bound<'_, PyAny>, problem: &str| -> PyResult<PyErr> {
        let error = terminal::invalid(
            FUNCTION,
            "layer",
            value.repr()?.to_string(),
            problem,
            "the name of a layer that every modality has, a mapping such as {'rna': 'log1p'}, or \
             None",
        );
        Ok(to_py_err(py, &error))
    };
    let Ok(mapping) = layer.cast::<PyMapping>() else {
        return Err(refused(layer, "it is neither a name nor a mapping")?);
    };
    let mut layers = vec![None; names.len()];
    for item in mapping.items()? {
        let Ok((modality, name)) = item.extract::<(String, String)>() else {
            return Err(refused(&item, "both parts must be strings")?);
        };
        let Some(at) = names.iter().position(|known| *known == modality) else {
            let error = plan.unknown_modality(&modality);
            return Err(to_py_err(py, &error));
        };
        layers[at] = Some(name);
    }
    Ok(layers)
}

/// The bytes that linking `modalities` to the joint cells of `joint` holds: the IDs of the joint
/// cells, of the largest modality's cells and of all features.
fn link_bytes(joint: &AtlasSchema, modalities: &[Arc<Plan>]) -> u64 {
    let cells = (modalities.iter()).map(|modality| modality.schema().n_cells);
    let features = (modalities.iter()).map(|modality| modality.schema().n_features);
    (joint.n_cells)
        .saturating_add(cells.max().unwrap_or(0))
        .saturating_add(features.sum())
        .saturating_mul(LINK_ID_BYTES)
}
