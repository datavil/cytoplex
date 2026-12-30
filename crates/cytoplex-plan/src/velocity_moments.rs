//! `velocity_moments`: the spliced and unspliced counts averaged over each cell's
//! neighbours, the first step of RNA velocity (issue #90).
//!
//! Does: hold scVelo's `pp.moments` arguments that apply to a graph that exists: the two
//! layers, the cell graph and the two layers written (scVelo's `Ms` and `Mu`). Checks them
//! against a plan: a layer the plan does not have is refused by name (`CP-E109`), and one of
//! integer counts is refused (`CP-E215`), as each cell must be scaled to one total first.
//! Its output schema adds two `float32` layers with the bound `n_cells x n_features`: a
//! cell has a value for every feature one of its neighbours has. Neither becomes the layer
//! later steps read by default.
//! Does not: normalise the layers (`normalize_total` does, once per layer), build the graph
//! (`neighbors` does), average anything (cytoplex-exec's `velocity_moments.rs`), or take
//! fewer neighbours than the graph has (scVelo's `n_neighbors`; deviations.md).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, LayerDtype, LayerSchema};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

const METHOD: &str = "velocity_moments";

/// The parameters of [`Plan::velocity_moments`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VelocityMoments {
    /// The layer of spliced counts, normalised.
    pub spliced: String,
    /// The layer of unspliced counts, normalised.
    pub unspliced: String,
    /// The cell graph whose edges are the neighbours.
    pub graph: String,
    /// The layer written from `spliced`.
    pub spliced_into: String,
    /// The layer written from `unspliced`.
    pub unspliced_into: String,
}

/// scVelo's names.
impl Default for VelocityMoments {
    fn default() -> Self {
        Self {
            spliced: "spliced".to_owned(),
            unspliced: "unspliced".to_owned(),
            graph: "connectivities".to_owned(),
            spliced_into: "Ms".to_owned(),
            unspliced_into: "Mu".to_owned(),
        }
    }
}

impl VelocityMoments {
    /// The two layers written.
    pub fn layers_into(&self) -> [&str; 2] {
        [&self.spliced_into, &self.unspliced_into]
    }

    pub(crate) fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let nnz = input
            .axis_len_bound(Axis::Cells)
            .saturating_mul(input.axis_len_bound(Axis::Features));
        (self.layers_into().into_iter()).fold(input.clone(), |schema, name| {
            let layer = LayerSchema {
                name: name.to_owned(),
                dtype: LayerDtype::Float32,
                nnz,
            };
            schema.with_layer(layer, false)
        })
    }
}

/// The arguments as `explain` prints them.
impl fmt::Display for VelocityMoments {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?}, {:?} on {:?} -> {:?}, {:?}",
            self.spliced, self.unspliced, self.graph, self.spliced_into, self.unspliced_into
        )
    }
}

impl Plan {
    /// This plan with the mean of `params.spliced` and of `params.unspliced` over each cell
    /// and its neighbours in `params.graph`, as two layers.
    ///
    /// # Errors
    /// `CP-E109` for a layer or a cell graph the plan does not have; `CP-E215` for a layer
    /// of integer counts, the same layer twice, or an output name that breaks format.md
    /// §2.1, differs from a layer of the plan only in case or is given twice; `CP-E216` if
    /// this plan ends in a sink.
    pub fn velocity_moments(
        self: &Arc<Self>,
        params: VelocityMoments,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        self.check_two_layers(METHOD, &params.spliced, &params.unspliced)?;
        for (parameter, name) in [
            ("spliced", &params.spliced),
            ("unspliced", &params.unspliced),
        ] {
            if self.layer_named(name)?.dtype == LayerDtype::Uint32 {
                return Err(Self::invalid_argument(
                    METHOD,
                    parameter,
                    &format!("'{name}'"),
                    "it holds integer counts, so a cell with more counts would weigh more in \
                     the mean of its neighbours",
                    &format!(
                        "the layer scaled to one total per cell first: \
                         .normalize_total(layer='{name}', into='{name}')"
                    ),
                ));
            }
        }
        self.output_schema()
            .graph(&params.graph)
            .filter(|graph| graph.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell graph", &params.graph))?;
        for (parameter, name) in [
            ("spliced_into", &params.spliced_into),
            ("unspliced_into", &params.unspliced_into),
        ] {
            self.check_member_name(METHOD, parameter, name, MemberGroup::Layers, name)?;
        }
        if (params.spliced_into).eq_ignore_ascii_case(&params.unspliced_into) {
            return Err(Self::invalid_argument(
                METHOD,
                "unspliced_into",
                &format!("'{}'", params.unspliced_into),
                &format!("spliced_into is '{}'", params.spliced_into),
                "two layer names that differ in more than case",
            ));
        }
        self.cross_cell(CrossCellOp::VelocityMoments { params })
    }

    /// Check that `spliced` and `unspliced` are two layers of the plan.
    ///
    /// # Errors
    /// `CP-E109` naming the first one the plan does not have; `CP-E215` for one layer twice.
    pub(crate) fn check_two_layers(
        &self,
        method: &str,
        spliced: &str,
        unspliced: &str,
    ) -> Result<(), CytoplexError> {
        self.layer_named(spliced)?;
        self.layer_named(unspliced)?;
        if spliced == unspliced {
            return Err(Self::invalid_argument(
                method,
                "unspliced",
                &format!("'{unspliced}'"),
                "spliced is the same layer",
                "the layer of unspliced counts, which is another one than that of the spliced",
            ));
        }
        Ok(())
    }
}
