//! The operators a stream runs on every block, in plan order (tasks 5.2, 5.8).
//!
//! Does: dispatch one block to per-cell maps (`normalize_total`, `log1p`, fused or
//! not), a cell step (`filter_cells`, `take_cells`, `with_cells`) or a feature selection
//! (the remap a `filter_features`/`select_features` step leaves for later blocks),
//! `scale`'s apply pass (task 6.4), a clustering's labels (task 6.8), Scrublet's
//! columns (task 6.12) or another step's values; say
//! whether an operator reads layers and which a block keeps after each operator
//! ([`kept_layers`], task 5.16); give each new stream counters of its own and
//! check them at the stream's end.
//! Does not: compute statistics passes or feature steps (the pipeline does, before the
//! output's stream).

use std::collections::BTreeSet;

use cytoplex_error::CytoplexError;

use crate::ambient_rna::AmbientMap;
use crate::annotate::CellTypeMap;
use crate::cell_block_pool::CellBlockPool;
use crate::cell_steps::CellStep;
use crate::cell_values::CellValueColumn;
use crate::clr::ClrMap;
use crate::cluster_labels::ClusterLabels;
use crate::downsample::DownsampleMap;
use crate::dsb::DsbMap;
use crate::elementwise::ElementwiseMaps;
use crate::feature_steps::FeatureSelection;
use crate::gene_scores::GeneScoreMap;
use crate::pearson::PearsonMap;
use crate::pipeline_block::PipelineBlock;
use crate::regress_out::RegressOutMap;
use crate::scale::ScaleMap;
use crate::scrublet_pass::DoubletColumns;
use crate::tfidf::TfidfMap;
use crate::velocity::VelocityMap;
use crate::velocity_moments::MomentMap;

/// One streamed operator.
#[derive(Debug, Clone)]
pub(crate) enum Operator {
    /// Per-cell maps.
    Maps(ElementwiseMaps),
    /// A cell filter, `take_cells` or `with_cells`.
    Cells(CellStep),
    /// The features kept by a feature filter or selection.
    Features(FeatureSelection),
    /// `scale`'s apply pass (task 6.4).
    Scale(ScaleMap),
    /// `normalize_pearson_residuals`' apply pass (issue #40).
    Pearson(PearsonMap),
    /// `regress_out`'s apply pass (issue #87).
    RegressOut(RegressOutMap),
    /// `tfidf`'s apply pass (issue #46).
    Tfidf(TfidfMap),
    /// `normalize_clr`'s apply pass (issue #60).
    Clr(ClrMap),
    /// `normalize_dsb`'s apply pass (issue #61).
    Dsb(DsbMap),
    /// The apply pass of a `downsample_counts` (issue #86).
    Downsample(DownsampleMap),
    /// A clustering's labels as a computed cell column (task 6.8).
    Labels(ClusterLabels),
    /// Scrublet's scores and calls as computed cell columns (task 6.12).
    Doublets(DoubletColumns),
    /// A step's values as a computed cell column (`dpt`, issue #41).
    Values(CellValueColumn),
    /// The apply pass of `score_genes` and `score_gene_sets` (issue #37).
    GeneScores(GeneScoreMap),
    /// The apply pass of `annotate_cell_types` (issue #38).
    CellTypes(CellTypeMap),
    /// The apply pass of `remove_ambient` (issue #39).
    Ambient(AmbientMap),
    /// The apply pass of `velocity_moments` (issue #90).
    Moments(MomentMap),
    /// The apply pass of `velocity` (issue #90).
    Velocity(VelocityMap),
}

impl Operator {
    /// Run the operator on `block`; `kept` are the layers the block keeps after it
    /// ([`kept_layers`]), so per-cell maps can free a layer between their maps.
    ///
    /// # Errors
    /// Those of the operator ([`ElementwiseMaps::apply`], [`CellStep::apply`],
    /// [`FeatureSelection::apply`]).
    pub(crate) fn apply(
        &self,
        block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
        kept: &BTreeSet<String>,
    ) -> Result<PipelineBlock, CytoplexError> {
        match self {
            Self::Maps(maps) => maps.apply(block, pool, store, kept),
            Self::Cells(step) => step.apply(block, pool),
            Self::Features(selection) => selection.apply(block, pool),
            Self::Scale(scale) => scale.apply(block, pool, store),
            Self::Pearson(residuals) => residuals.apply(block, pool, store),
            Self::RegressOut(residuals) => residuals.apply(block, pool, store),
            Self::Tfidf(tfidf) => tfidf.apply(block, pool, store),
            Self::Clr(clr) => clr.apply(block, pool, store),
            Self::Dsb(dsb) => dsb.apply(block, pool, store),
            Self::Downsample(counts) => counts.apply(block, pool, store),
            Self::Labels(labels) => labels.apply(block),
            Self::Doublets(columns) => columns.apply(block),
            Self::Values(column) => column.apply(block),
            Self::GeneScores(scores) => scores.apply(block, store),
            Self::CellTypes(types) => types.apply(block, store),
            Self::Ambient(ambient) => ambient.apply(block, pool, store),
            Self::Moments(moments) => moments.apply(block, pool, kept),
            Self::Velocity(velocity) => velocity.apply(block, pool, store),
        }
    }

    /// Whether it needs the blocks' layers (a feature selection only remaps what is there).
    pub(crate) fn reads_layers(&self) -> bool {
        match self {
            Self::Maps(_)
            | Self::Scale(_)
            | Self::Pearson(_)
            | Self::RegressOut(_)
            | Self::Tfidf(_)
            | Self::Clr(_)
            | Self::Dsb(_)
            | Self::GeneScores(_)
            | Self::Ambient(_)
            // It gives layers, which a stream of cells alone does not need.
            | Self::Moments(_)
            | Self::Velocity(_)
            | Self::Downsample(_)
            | Self::CellTypes(_) => true,
            Self::Cells(step) => step.reads_layers(),
            Self::Features(_) | Self::Labels(_) | Self::Doublets(_) | Self::Values(_) => false,
        }
    }

    /// Whether the cells or cell columns it gives come from the blocks' layers, so that even
    /// a stream without output layers has to read them (a map only gives a layer).
    pub(crate) fn columns_need_layers(&self) -> bool {
        match self {
            Self::Cells(step) => step.reads_layers(),
            Self::GeneScores(_) | Self::Ambient(_) | Self::CellTypes(_) => true,
            Self::Maps(_)
            | Self::Features(_)
            | Self::Scale(_)
            | Self::Pearson(_)
            | Self::RegressOut(_)
            | Self::Tfidf(_)
            | Self::Clr(_)
            | Self::Dsb(_)
            | Self::Downsample(_)
            | Self::Moments(_)
            | Self::Velocity(_)
            | Self::Labels(_)
            | Self::Doublets(_)
            | Self::Values(_) => false,
        }
    }

    /// The layers it reads from a block (task 5.16). A feature selection remaps whatever
    /// layers a block carries and reads none of its own.
    pub(crate) fn read_layers(&self) -> Vec<&str> {
        match self {
            Self::Maps(maps) => maps.input_layers().collect(),
            Self::Cells(step) => step.layers(),
            Self::Scale(scale) => vec![scale.input_layer()],
            Self::Pearson(residuals) => vec![residuals.input_layer()],
            Self::RegressOut(residuals) => vec![residuals.input_layer()],
            Self::Tfidf(tfidf) => vec![tfidf.input_layer()],
            Self::Clr(clr) => vec![clr.input_layer()],
            Self::Dsb(dsb) => vec![dsb.input_layer()],
            Self::GeneScores(scores) => vec![scores.input_layer()],
            Self::Downsample(counts) => vec![counts.input_layer()],
            Self::CellTypes(types) => vec![types.input_layer()],
            Self::Ambient(ambient) => vec![ambient.input_layer()],
            Self::Velocity(velocity) => velocity.input_layers().to_vec(),
            // Its layers were gathered in its pass.
            Self::Moments(_) => Vec::new(),
            Self::Features(_) | Self::Labels(_) | Self::Doublets(_) | Self::Values(_) => Vec::new(),
        }
    }

    /// The same operator for a new stream (its counters at zero).
    pub(crate) fn fresh(&self) -> Self {
        match self {
            Self::Cells(step) => Self::Cells(step.fresh()),
            other => other.clone(),
        }
    }

    /// At the end of a stream: the error a `take_cells` reports if some of its cells
    /// never reached it.
    pub(crate) fn check_end(&self) -> Result<(), CytoplexError> {
        match self {
            Self::Cells(step) => step.check_end(),
            _ => Ok(()),
        }
    }
}

/// The layers a block keeps before the first of `operators` and after each of them: those
/// a later operator reads or the stream outputs (`output`). One set more than
/// operators; the stream drops (to its pool) every other layer as soon as it may, so a
/// layer no later step reads is neither carried nor copied by a feature selection (task
/// 5.16). The last set is `output`.
pub(crate) fn kept_layers(
    operators: &[Operator],
    output: &BTreeSet<String>,
) -> Vec<BTreeSet<String>> {
    let mut kept = vec![output.clone()];
    for operator in operators.iter().rev() {
        let mut before = kept.last().cloned().unwrap_or_default();
        before.extend(operator.read_layers().into_iter().map(str::to_owned));
        kept.push(before);
    }
    kept.reverse();
    kept
}

/// The features (store positions) whose stored values a stream over `operators` giving the
/// layers `output` can use, so the other feature blocks need no read (issue 35). `None` for
/// every feature: an output layer no feature selection narrows, a map, `scale`, residuals
/// gene scores or cell types (their checks and cell totals cover every feature), or a cell step over
/// whole rows (a QC metric).
pub(crate) fn read_features(
    operators: &[Operator],
    output: &BTreeSet<String>,
) -> Option<BTreeSet<u32>> {
    let mut features = BTreeSet::new();
    for operator in operators {
        match operator {
            Operator::Maps(_)
            | Operator::Scale(_)
            | Operator::Pearson(_)
            | Operator::RegressOut(_)
            | Operator::Tfidf(_)
            | Operator::Clr(_)
            | Operator::Dsb(_)
            | Operator::GeneScores(_)
            | Operator::Ambient(_)
            | Operator::Moments(_)
            | Operator::Velocity(_)
            | Operator::Downsample(_)
            | Operator::CellTypes(_) => {
                return None;
            }
            Operator::Cells(step) => {
                if !step.add_features(&mut features) {
                    return None;
                }
            }
            // Later steps and the output see the selected features only.
            Operator::Features(selection) => {
                features.extend(selection.old_features());
                return Some(features);
            }
            Operator::Labels(_) | Operator::Doublets(_) | Operator::Values(_) => {}
        }
    }
    output.is_empty().then_some(features)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cytoplex_plan::MapElementwise;

    /// `normalize_total(10)` of `counts` into `norm`, then `log1p` of `norm` into `log1p`.
    fn normalize_then_log1p() -> Vec<MapElementwise> {
        serde_json::from_str(
            r#"[{"op": {"op": "normalize_total", "target_sum": 10.0}, "layer": "counts", "into": "norm"},
                {"op": {"op": "log1p"}, "layer": "norm", "into": "log1p"}]"#,
        )
        .unwrap()
    }

    #[test]
    fn a_layer_is_kept_until_its_last_reader() {
        // normalize_total (counts -> norm), then log1p (norm -> log1p), output log1p.
        let operators: Vec<Operator> = normalize_then_log1p()
            .into_iter()
            .map(|map| Operator::Maps(ElementwiseMaps::new(vec![map], None)))
            .collect();
        let set = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
        let output: BTreeSet<String> = set(&["log1p"]);
        assert_eq!(
            kept_layers(&operators, &output),
            [
                set(&["counts", "log1p", "norm"]),
                set(&["log1p", "norm"]),
                output.clone()
            ]
        );
        assert_eq!(kept_layers(&[], &output), [output]);
    }
}
