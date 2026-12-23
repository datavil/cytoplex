//! Recomputed columns (task 5.11, plan 3.8 Open (1)): the recipe of a stored derived
//! column, from the plan that wrote the store.
//!
//! Does: a cytoplex sink records the plan JSON that wrote a store in its `provenance.json`
//! (format.md §9) and, for a column a `with_cells`/`with_features` computed from one layer,
//! `lineage` naming that layer and the node (format.md §8). [`Recipes`] reads that plan
//! back (`Plan::from_json`, no store read) and finds the expression of the node named
//! by a column's lineage; [`Recipes::substitute`] replaces each `.recompute()` leaf of
//! an expression with that expression, so the step computes the column again from the
//! layer as it is at that step, over the cells and features present there (a QC metric
//! over the features a filter kept). The expression was resolved when the writing plan was
//! built (R6) and computes the same dtype the plan declared for the column, so a store
//! read without filters recomputes exactly the stored values. [`provenance_plan`]
//! rebuilds the whole plan that wrote a store (task 8.5).
//! Does not: recompute a column without lineage (`CP-E302`, refused when the plan is
//! built) or one whose store holds no plan computing it (`CP-E303`: imported stores,
//! columns carried over from an earlier store, hand-written lineage).

use std::path::Path;
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, Axis, ExprNode, Source};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{Columns, Plan};
use cytoplex_store::AtlasSource;

/// The recipes of a store's derived columns, the writing plan read on first use.
pub(crate) struct Recipes<'a> {
    source: &'a AtlasSource,
    schema: &'a AtlasSchema,
    plan: Option<StoredPlan>,
}

/// The plan in a store's `provenance.json`, or why there is none.
#[derive(Clone)]
enum StoredPlan {
    Found(Arc<Plan>),
    Missing(String),
}

impl<'a> Recipes<'a> {
    /// The recipes of the store `source`, whose schema is `schema`.
    pub(crate) fn new(source: &'a AtlasSource, schema: &'a AtlasSchema) -> Self {
        Self {
            source,
            schema,
            plan: None,
        }
    }

    /// `node` with every `.recompute()` leaf of the `axis` table replaced by the
    /// expression that computed it; `node` itself (shared) when it has none.
    ///
    /// # Errors
    /// `CP-E302` for a column without lineage, `CP-E303` when the store's
    /// `provenance.json` holds no plan computing it.
    pub(crate) fn substitute(
        &mut self,
        node: &Arc<ExprNode>,
        axis: Axis,
    ) -> Result<Arc<ExprNode>, CytoplexError> {
        Ok(match &**node {
            ExprNode::Source(Source::Recompute { name }) => self.recipe(name, axis)?,
            // The expression an outlier flag judges may recompute a column (task 6.22).
            ExprNode::Source(Source::Outlier(outlier)) => {
                let input = outlier.input.node();
                let new = self.substitute(input, Axis::Cells)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Source(Source::Outlier(Box::new(
                        outlier.with_input_node(new.as_ref().clone()),
                    ))))
                }
            }
            ExprNode::Source(_) | ExprNode::Literal(_) => Arc::clone(node),
            ExprNode::Binary { op, left, right } => {
                let new_left = self.substitute(left, axis)?;
                let new_right = self.substitute(right, axis)?;
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Binary {
                        op: *op,
                        left: new_left,
                        right: new_right,
                    })
                }
            }
            ExprNode::Not(input) => {
                let new = self.substitute(input, axis)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Not(new))
                }
            }
            ExprNode::Str { function, input } => {
                let new = self.substitute(input, axis)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Str {
                        function: function.clone(),
                        input: new,
                    })
                }
            }
            ExprNode::Null { test, input } => {
                let new = self.substitute(input, axis)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Null {
                        test: *test,
                        input: new,
                    })
                }
            }
            ExprNode::Log1p(input) => {
                let new = self.substitute(input, axis)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Log1p(new))
                }
            }
            ExprNode::IsIn { input, values } => {
                let new = self.substitute(input, axis)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::IsIn {
                        input: new,
                        values: Arc::clone(values),
                    })
                }
            }
            ExprNode::Replace { input, mapping } => {
                let new = self.substitute(input, axis)?;
                if Arc::ptr_eq(&new, input) {
                    Arc::clone(node)
                } else {
                    Arc::new(ExprNode::Replace {
                        input: new,
                        mapping: Arc::clone(mapping),
                    })
                }
            }
        })
    }

    /// The expression that computed column `name` of the `axis` table.
    fn recipe(&mut self, name: &str, axis: Axis) -> Result<Arc<ExprNode>, CytoplexError> {
        let (kind, function) = match axis {
            Axis::Cells => ("cell column", "cell_column"),
            Axis::Features => ("feature column", "feature_column"),
        };
        let expression = format!("{function}('{name}').recompute()");
        let table = match axis {
            Axis::Cells => &self.schema.cells,
            Axis::Features => &self.schema.features,
        };
        let Some(lineage) = table
            .columns
            .iter()
            .find(|column| column.name == name)
            .and_then(|column| column.lineage.as_ref())
        else {
            return Err(CytoplexError::NoLineage {
                expression,
                kind: kind.to_owned(),
                column: name.to_owned(),
            });
        };
        let no_recipe = |problem: String| CytoplexError::NoRecipe {
            expression: expression.clone(),
            kind: kind.to_owned(),
            column: name.to_owned(),
            problem,
        };
        let plan = match self.plan()? {
            StoredPlan::Found(plan) => plan,
            StoredPlan::Missing(problem) => {
                return Err(no_recipe(format!(
                    "{problem} (its lineage names node {})",
                    lineage.node
                )));
            }
        };
        // A column computed before a collect() keeps its lineage, and that step is in the
        // recorded plan below the collect (issue #26).
        let node = plan
            .staged_nodes()
            .find(|node| node.id().to_string() == lineage.node);
        let found = match (node, axis) {
            (Some(Plan::WithColumns(node)), Axis::Cells) => match node.params().columns() {
                Columns::Cells(columns) => columns
                    .iter()
                    .find(|(column, _)| column == name)
                    .map(|(_, expr)| Arc::clone(expr.node())),
                Columns::Features(_) => None,
            },
            (Some(Plan::WithColumns(node)), Axis::Features) => match node.params().columns() {
                Columns::Features(columns) => columns
                    .iter()
                    .find(|(column, _)| column == name)
                    .map(|(_, expr)| Arc::clone(expr.node())),
                Columns::Cells(_) => None,
            },
            _ => None,
        };
        found.ok_or_else(|| {
            no_recipe(format!(
                "node {} of the plan in provenance.json does not compute it (a column carried \
                 over from an earlier store keeps that store's lineage)",
                lineage.node
            ))
        })
    }

    /// The plan in the store's `provenance.json`, read once.
    fn plan(&mut self) -> Result<StoredPlan, CytoplexError> {
        match &self.plan {
            Some(plan) => Ok(plan.clone()),
            None => {
                let plan = read_plan(self.source)?;
                self.plan = Some(plan.clone());
                Ok(plan)
            }
        }
    }
}

/// The plan that wrote the store `source`, rebuilt from its `provenance.json`
/// (format.md §9, task 8.5): the plan whose output the sink wrote, without the sink
/// (a store written before 8.5 recorded the sink too; it is dropped). Sinking it again
/// writes the same store, apart from `provenance.json`'s `run` (§10.3). Reads only
/// `provenance.json`.
///
/// # Errors
/// `CP-E304` if the store has no readable `provenance.json`, or it records no plan (an
/// import) or one that does not read back; `CP-E127` if the store was replaced.
pub fn provenance_plan(source: &AtlasSource) -> Result<Arc<Plan>, CytoplexError> {
    match read_plan(source)? {
        StoredPlan::Found(plan) => Ok(match &*plan {
            Plan::Sink(node) => node.input().map_or(Arc::clone(&plan), Arc::clone),
            _ => plan,
        }),
        StoredPlan::Missing(problem) => Err(CytoplexError::NoProvenancePlan {
            store: source.path().display().to_string(),
            problem,
        }),
    }
}

/// The plan recorded in the store, or why there is none.
///
/// # Errors
/// `CP-E127` if the store was replaced since it was scanned.
fn read_plan(source: &AtlasSource) -> Result<StoredPlan, CytoplexError> {
    if source.h5ad().is_some() {
        return Ok(StoredPlan::Missing(
            "it is an .h5ad file or AnnData .zarr folder, which records no cytoplex plan; only a store written by sink_zarr does"
                .to_owned(),
        ));
    }
    let path = source.path().join("provenance.json");
    match source.provenance() {
        Ok(text) => Ok(recorded_plan(&text, &path)),
        Err(changed @ CytoplexError::StoreChanged { .. }) => Err(changed),
        Err(CytoplexError::StoreIo { detail, .. }) => Ok(StoredPlan::Missing(format!(
            "{} cannot be read ({detail})",
            path.display()
        ))),
        Err(error) => Err(error),
    }
}

/// The plan in `text`, the `provenance.json` at `path`.
fn recorded_plan(text: &[u8], path: &Path) -> StoredPlan {
    let provenance: serde_json::Value = match serde_json::from_slice(text) {
        Ok(provenance) => provenance,
        Err(error) => {
            return StoredPlan::Missing(format!("{} is not JSON ({error})", path.display()));
        }
    };
    match provenance.get("plan") {
        Some(serde_json::Value::Null) | None => StoredPlan::Missing(
            "provenance.json records no plan (the store was not written by a cytoplex sink)"
                .to_owned(),
        ),
        Some(plan) => match Plan::from_json(&plan.to_string()) {
            Ok(plan) => StoredPlan::Found(plan),
            Err(error) => StoredPlan::Missing(format!(
                "the plan in provenance.json cannot be read ({error})"
            )),
        },
    }
}
