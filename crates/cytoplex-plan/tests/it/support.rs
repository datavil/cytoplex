//! A test-only reference evaluator for task 4.4's "optimized results equal unoptimized
//! results": no executor exists before 5.x, so this runs a logical plan, and an
//! optimized plan, over a small seeded dataset in memory, and the tests compare what
//! each output reads.
//!
//! Every node's semantics live in one function used by both runs, so a difference can
//! only come from the rewrites (moved filters, left-out nodes, fused passes, shared
//! sub-plans, a scan reading less). The values follow the node's scope, not the real
//! algorithm: `normalize_total`, `log1p`, `scale` and the filters are computed for real;
//! `highly_variable_genes`, `pca`, `neighbors` and the clusterings are stand-ins that
//! depend on every cell (statistics over cells, pairwise distances, ranks), as the real
//! ones do, so moving a filter past one changes the result. A member missing from a
//! run's data (a scan that read too little) is an error. The dataset has the
//! synthetic fixture's edge cases (`tests/fixtures/synthetic.py`): batches, an all-zero
//! cell and an all-zero feature, nulls, a stored derived column with lineage.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cytoplex_core::{
    AtlasSchema, Axis, ColumnDtype, Expr, ExprAxis, ExprNode, FeatureIds, FeatureQcMetric, Source,
};
use cytoplex_plan::{
    ClrPer, Columns, CountTarget, CrossCellOp, DSB_PSEUDOCOUNT, ElementwiseOp, GivenValues,
    JoinedValues, MapElementwise, Member, Members, Operation, OptimizeOptions, OptimizedPlan,
    Output, Plan, Predicate, hvg_columns, loadings_name, optimize, pca_components,
    velocity_columns,
};
use polars::prelude::*;

pub const N_CELLS: usize = 24;
pub const N_FEATURES: usize = 6;

/// Cell `c3` and feature `G4` are all zero.
const ZERO_CELL: usize = 3;
const ZERO_FEATURE: usize = 4;

/// The store: every member's values.
#[derive(Debug, Clone)]
pub struct Data {
    pub cells: DataFrame,
    pub features: DataFrame,
    pub layers: BTreeMap<String, Vec<Vec<f64>>>,
    pub embeddings: BTreeMap<String, (Axis, Vec<Vec<f64>>)>,
    pub graphs: BTreeMap<String, Vec<Vec<f64>>>,
    /// Stored derived cell columns and the layer each was computed from.
    pub lineage: BTreeMap<String, String>,
}

/// A small deterministic generator (no shared RNG, memory/test_seed_isolation.md).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

pub fn cell_ids() -> Vec<String> {
    (0..N_CELLS).map(|cell| format!("c{cell}")).collect()
}

pub fn feature_id_list() -> Vec<String> {
    (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect()
}

/// The seeded dataset.
pub fn dataset() -> Data {
    let mut random = Lcg(42);
    let counts: Vec<Vec<f64>> = (0..N_CELLS)
        .map(|cell| {
            (0..N_FEATURES)
                .map(|feature| {
                    let draw = random.next() % 8;
                    if cell == ZERO_CELL || feature == ZERO_FEATURE || draw < 4 {
                        0.0
                    } else {
                        // Batch b2 sequenced deeper.
                        (draw - 3 + 2 * u64::from(cell % 3 == 2)) as f64
                    }
                })
                .collect()
        })
        .collect();
    let log1p: Vec<Vec<f64>> = counts
        .iter()
        .map(|row| row.iter().map(|value| value.ln_1p()).collect())
        .collect();
    let totals: Vec<f32> = counts
        .iter()
        .map(|row| row.iter().sum::<f64>() as f32)
        .collect();
    let batch: Vec<String> = (0..N_CELLS).map(|cell| format!("b{}", cell % 3)).collect();
    let score: Vec<Option<i32>> = (0..N_CELLS)
        .map(|cell| (cell % 7 != 5).then(|| (cell as i32 * 7) % 11 - 3))
        .collect();
    let cells = DataFrame::new(
        N_CELLS,
        vec![
            Column::new("cell_id".into(), cell_ids()),
            Column::new("batch".into(), batch),
            Column::new("score".into(), score),
            Column::new("total_counts".into(), totals),
        ],
    )
    .unwrap();
    let means: Vec<f64> = (0..N_FEATURES)
        .map(|feature| counts.iter().map(|row| row[feature]).sum::<f64>() / N_CELLS as f64)
        .collect();
    let features = DataFrame::new(
        N_FEATURES,
        vec![
            Column::new("feature_id".into(), feature_id_list()),
            Column::new(
                "symbol".into(),
                (0..N_FEATURES)
                    .map(|feature| format!("S{feature}"))
                    .collect::<Vec<_>>(),
            ),
            Column::new(
                "highly_variable".into(),
                (0..N_FEATURES)
                    .map(|feature| (feature != 2).then_some(feature % 2 == 0))
                    .collect::<Vec<_>>(),
            ),
            Column::new("mean".into(), means),
        ],
    )
    .unwrap();
    let x_pca: Vec<Vec<f64>> = (0..N_CELLS)
        .map(|_| (0..3).map(|_| random.next() as f64 / 1e9 - 2.0).collect())
        .collect();
    let pcs: Vec<Vec<f64>> = (0..N_FEATURES)
        .map(|_| (0..2).map(|_| random.next() as f64 / 1e9).collect())
        .collect();
    let connectivities: Vec<Vec<f64>> = (0..N_CELLS)
        .map(|left| {
            (0..N_CELLS)
                .map(|right| f64::from(u8::from((left + right) % 4 == 0)))
                .collect()
        })
        .collect();
    Data {
        cells,
        features,
        layers: BTreeMap::from([("counts".to_owned(), counts), ("log1p".to_owned(), log1p)]),
        embeddings: BTreeMap::from([
            ("X_pca".to_owned(), (Axis::Cells, x_pca)),
            ("PCs".to_owned(), (Axis::Features, pcs)),
        ]),
        graphs: BTreeMap::from([("connectivities".to_owned(), connectivities)]),
        lineage: BTreeMap::from([("total_counts".to_owned(), "counts".to_owned())]),
    }
}

const SCHEMA: &str = r#"{
  "n_cells": 24,
  "n_features": 6,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "batch", "dtype": "Enum", "n_categories": 3, "ordered": false},
    {"name": "score", "dtype": "Int32"},
    {"name": "total_counts", "dtype": "Float32", "lineage": {"layer": "counts", "node": "n2"}}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 6, "ordered": false},
    {"name": "highly_variable", "dtype": "Boolean"},
    {"name": "mean", "dtype": "Float64"}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 60},
    {"name": "log1p", "dtype": "float32", "nnz": 60}
  ],
  "embeddings": [
    {"name": "X_pca", "axis": "cells", "width": 3, "dtype": "float32"},
    {"name": "PCs", "axis": "features", "width": 2, "dtype": "float32"}
  ],
  "graphs": [
    {"name": "connectivities", "axis": "cells", "dtype": "float32", "nnz": 150}
  ]
}"#;

/// The scan of the dataset's store.
pub fn scan() -> Arc<Plan> {
    let schema: AtlasSchema = serde_json::from_str(SCHEMA).unwrap();
    let symbols = (0..N_FEATURES).map(|feature| Some(format!("S{feature}")));
    Plan::scan(
        "synthetic.cpx",
        schema,
        FeatureIds::new(feature_id_list()).with_symbols(symbols),
    )
}

// --- Running plans ----------------------------------------------------------------

/// The data of `plan`, run node by node as built.
pub fn run_logical(plan: &Arc<Plan>, store: &Data) -> Result<Data, String> {
    let mut chain: Vec<&Plan> = plan.nodes().collect();
    chain.reverse();
    let mut data = store.clone();
    for node in chain.into_iter().skip(1) {
        apply(node, &mut data)?;
    }
    Ok(data)
}

/// The data of each output of `plan`, run node by node over the arena.
pub fn run_optimized(plan: &OptimizedPlan, store: &Data) -> Vec<Result<Data, String>> {
    let mut results: Vec<Result<Data, String>> = Vec::with_capacity(plan.nodes().len());
    for node in plan.nodes() {
        let result = match node.operation() {
            Operation::Scan { reads, .. } => Ok(load(store, reads)),
            operation => {
                let input = node.input().expect("only a scan has no input");
                results[input].clone().and_then(|mut data| {
                    match operation {
                        Operation::Node(logical) => apply(logical, &mut data)?,
                        Operation::Fused { maps, writes } => apply_fused(maps, writes, &mut data)?,
                        Operation::Scan { .. } => unreachable!(),
                    }
                    Ok(data)
                })
            }
        };
        results.push(result);
    }
    plan.outputs()
        .iter()
        .map(|output| results[output.node()].clone())
        .collect()
}

/// The store with only `reads` (and the ID columns).
fn load(store: &Data, reads: &Members) -> Data {
    let columns = |frame: &DataFrame, id: &str, keep: &dyn Fn(&str) -> bool| {
        let names: Vec<PlSmallStr> = frame
            .get_column_names()
            .into_iter()
            .filter(|name| name.as_str() == id || keep(name.as_str()))
            .cloned()
            .collect();
        frame.select(names).unwrap()
    };
    let has = |member: Member| reads.contains(&member);
    Data {
        cells: columns(&store.cells, "cell_id", &|name| {
            has(Member::CellColumn(name.to_owned()))
        }),
        features: columns(&store.features, "feature_id", &|name| {
            has(Member::FeatureColumn(name.to_owned()))
        }),
        layers: filtered(&store.layers, |name| has(Member::Layer(name.to_owned()))),
        embeddings: filtered(&store.embeddings, |name| {
            has(Member::Embedding(name.to_owned()))
        }),
        graphs: filtered(&store.graphs, |name| has(Member::Graph(name.to_owned()))),
        lineage: store.lineage.clone(),
    }
}

fn filtered<V: Clone>(
    map: &BTreeMap<String, V>,
    keep: impl Fn(&str) -> bool,
) -> BTreeMap<String, V> {
    map.iter()
        .filter(|(name, _)| keep(name))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// What a terminal reading `reads` sees of `data`, as text (exact: floats print their
/// shortest round-trip form): the IDs in order, then each member.
pub fn view(data: &Data, reads: &Members) -> BTreeMap<String, String> {
    let mut view = BTreeMap::new();
    view.insert(
        "cell_id".to_owned(),
        format!("{:?}", ids(&data.cells, "cell_id")),
    );
    view.insert(
        "feature_id".to_owned(),
        format!("{:?}", ids(&data.features, "feature_id")),
    );
    for member in reads {
        let text = match member {
            Member::Layer(name) => data.layers.get(name).map(|rows| format!("{rows:?}")),
            Member::CellColumn(name) => column_text(&data.cells, name),
            Member::FeatureColumn(name) => column_text(&data.features, name),
            Member::Embedding(name) => data.embeddings.get(name).map(|value| format!("{value:?}")),
            Member::Graph(name) => data.graphs.get(name).map(|rows| format!("{rows:?}")),
        };
        view.insert(
            member.to_string(),
            text.unwrap_or_else(|| "MISSING".to_owned()),
        );
    }
    view
}

fn column_text(frame: &DataFrame, name: &str) -> Option<String> {
    let column = frame.column(name).ok()?;
    let values: Vec<String> = column
        .as_materialized_series()
        .iter()
        .map(|value| format!("{value:?}"))
        .collect();
    Some(format!("{:?} {values:?}", column.dtype()))
}

pub fn ids(frame: &DataFrame, name: &str) -> Vec<String> {
    let values = frame.column(name).unwrap().str().unwrap();
    (0..values.len())
        .map(|row| values.get(row).unwrap().to_owned())
        .collect()
}

/// Checks that every output of the optimized plan of `outputs` (with `options`) sees
/// what the logical plan's run sees. Returns a message on the first difference.
pub fn check_equal(
    outputs: &[Output],
    optimized: &OptimizedPlan,
    options: OptimizeOptions,
) -> Result<(), String> {
    let projection = options.projection_pushdown;
    let store = dataset();
    let runs = run_optimized(optimized, &store);
    for (position, (output, run)) in outputs.iter().zip(runs).enumerate() {
        match (run_logical(output.plan(), &store), run) {
            (Ok(logical), Ok(optimized_data)) => {
                let (left, right) = (
                    view(&logical, output.reads()),
                    view(&optimized_data, output.reads()),
                );
                if left != right {
                    let key = left
                        .keys()
                        .find(|key| left.get(*key) != right.get(*key))
                        .unwrap();
                    return Err(format!(
                        "output {position}: {key} differs\nlogical:   {}\noptimized: {}\nplan:\n{optimized}",
                        left[key], right[key]
                    ));
                }
            }
            (Ok(_), Err(error)) => {
                return Err(format!(
                    "output {position}: only the optimized run fails: {error}\n{optimized}"
                ));
            }
            // Leaving out an unused node may skip its error (deviations.md), and only
            // that: the same plan without projection pushdown must fail too.
            (Err(_), Ok(_)) if projection => {
                let without = OptimizeOptions {
                    projection_pushdown: false,
                    ..options
                };
                let rerun = run_optimized(&optimize(outputs, without), &store);
                if rerun[position].is_ok() {
                    return Err(format!(
                        "output {position}: a rule other than projection pushdown removed an error\n{optimized}"
                    ));
                }
            }
            (Err(error), Ok(_)) => {
                return Err(format!(
                    "output {position}: only the logical run fails: {error}\n{optimized}"
                ));
            }
            (Err(_), Err(_)) => {}
        }
    }
    Ok(())
}

// --- Node semantics ---------------------------------------------------------------

fn apply(plan: &Plan, data: &mut Data) -> Result<(), String> {
    match plan {
        Plan::Scan(_) => Err("a scan is not applied".to_owned()),
        Plan::WithDefaultLayer(_) | Plan::OnDevice(_) | Plan::Sink(_) => Ok(()),
        Plan::Filter(node) => match node.params().predicate() {
            Predicate::Cells(predicate) => {
                let rows = mask(&evaluate(predicate, data)?)?;
                select_cells(data, &rows);
                Ok(())
            }
            Predicate::Features(predicate) => {
                let rows = mask(&evaluate(predicate, data)?)?;
                select_features(data, &rows);
                Ok(())
            }
        },
        Plan::SelectFeatures(node) => {
            let rows = positions(
                &ids(&data.features, "feature_id"),
                node.params().feature_ids(),
            )?;
            select_features(data, &rows);
            Ok(())
        }
        Plan::TakeCells(node) => {
            let rows = positions(&ids(&data.cells, "cell_id"), node.params().cell_ids())?;
            select_cells(data, &rows);
            Ok(())
        }
        Plan::SampleCells(node) => {
            // A stand-in draw: the first of each group in an order of the cells' IDs alone.
            let sample = node.params();
            let labels: Vec<Option<String>> = match sample.by() {
                Some(by) => data
                    .cells
                    .column(by)
                    .and_then(|column| column.cast(&DataType::String))
                    .map_err(|error| error.to_string())?
                    .str()
                    .map_err(|error| error.to_string())?
                    .iter()
                    .map(|label| label.map(str::to_owned))
                    .collect(),
                None => vec![Some(String::new()); data.cells.height()],
            };
            let ids = ids(&data.cells, "cell_id");
            let mut groups: BTreeMap<&Option<String>, Vec<usize>> = BTreeMap::new();
            for (row, label) in labels.iter().enumerate() {
                groups.entry(label).or_default().push(row);
            }
            let mut rows = Vec::new();
            for mut group in groups.into_values() {
                group.sort_by_key(|&row| ids[row].bytes().rev().collect::<Vec<_>>());
                group.truncate(sample.size().of(group.len() as u64) as usize);
                rows.extend(group);
            }
            rows.sort_unstable();
            select_cells(data, &rows);
            Ok(())
        }
        Plan::MapElementwise(node) => {
            let map = node.params();
            let input = layer(data, map.layer())?;
            let median = median_total(map, input);
            let rows = input.iter().map(|row| map_row(map, row, median)).collect();
            data.layers.insert(map.output_layer().to_owned(), rows);
            Ok(())
        }
        Plan::CrossCell(node) => cross_cell(node.params().op(), data),
        Plan::WithColumns(node) => match node.params().columns() {
            Columns::Cells(columns) => {
                let values = columns
                    .iter()
                    .map(|(name, expr)| Ok(evaluate(expr, data)?.with_name(name.as_str().into())))
                    .collect::<Result<Vec<_>, String>>()?;
                for value in values {
                    data.cells.with_column(value.into_column()).unwrap();
                }
                Ok(())
            }
            Columns::Features(columns) => {
                let values = columns
                    .iter()
                    .map(|(name, expr)| Ok(evaluate(expr, data)?.with_name(name.as_str().into())))
                    .collect::<Result<Vec<_>, String>>()?;
                for value in values {
                    data.features.with_column(value.into_column()).unwrap();
                }
                Ok(())
            }
        },
        Plan::JoinTable(node) => {
            let join = node.params();
            let (table, key) = match join.axis() {
                Axis::Cells => (&mut data.cells, "cell_id"),
                Axis::Features => (&mut data.features, "feature_id"),
            };
            let present = ids(table, key);
            for column in join.columns() {
                // Floats as they are; a stand-in (the row) for the other dtypes.
                let values: Vec<Option<f64>> = present
                    .iter()
                    .map(|id| {
                        let row = join.ids().iter().position(|known| known == id)?;
                        match &column.values {
                            JoinedValues::Float(values) => values[row],
                            _ => Some(row as f64),
                        }
                    })
                    .collect();
                let values = Series::new(column.name.as_str().into(), values);
                table.with_column(values.into_column()).unwrap();
            }
            Ok(())
        }
        Plan::Neighbors(node) => {
            let params = node.params();
            let (_, rows) = data
                .embeddings
                .get(&params.embedding)
                .ok_or_else(|| format!("missing embedding {}", params.embedding))?;
            let width = params.n_components.map_or(usize::MAX, |n| n as usize);
            let distances: Vec<Vec<f64>> = rows
                .iter()
                .map(|left| {
                    rows.iter()
                        .map(|right| {
                            left.iter()
                                .zip(right)
                                .take(width)
                                .map(|(a, b)| (a - b).abs())
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let connectivities = distances
                .iter()
                .map(|row| row.iter().map(|distance| 1.0 / (1.0 + distance)).collect())
                .collect();
            let (distance_name, connectivity_name) = params.graph_names();
            data.graphs.insert(distance_name, distances);
            data.graphs.insert(connectivity_name, connectivities);
            Ok(())
        }
        Plan::Cluster(node) => {
            let params = node.params();
            let graph = data
                .graphs
                .get(&params.graph)
                .ok_or_else(|| format!("missing graph {}", params.graph))?;
            let sums: Vec<f64> = graph
                .iter()
                .map(|row| row.iter().sum::<f64>() * params.resolution)
                .collect();
            let labels: Vec<String> = sums
                .iter()
                .enumerate()
                .map(|(cell, sum)| {
                    let rank = sums
                        .iter()
                        .enumerate()
                        .filter(|(other, value)| *value < sum || (*value == sum && *other < cell))
                        .count();
                    format!("c{}", rank % 3)
                })
                .collect();
            data.cells
                .with_column(Column::new(params.into.as_str().into(), labels))
                .unwrap();
            Ok(())
        }
        Plan::Umap(node) => {
            // A stand-in layout: each cell's graph row sum, then the seed, per dimension.
            let params = node.params();
            let graph = data
                .graphs
                .get(&params.graph)
                .ok_or_else(|| format!("missing graph {}", params.graph))?;
            let rows = graph
                .iter()
                .map(|row| {
                    let sum = row.iter().sum::<f64>();
                    (0..params.n_components)
                        .map(|axis| sum * (axis + 1) as f64 + params.seed as f64)
                        .collect()
                })
                .collect();
            data.embeddings
                .insert(params.into.clone(), (Axis::Cells, rows));
            Ok(())
        }
        Plan::Diffmap(node) => {
            // A stand-in map: each cell's graph row sum, then the seed, per component.
            let params = node.params();
            let graph = data
                .graphs
                .get(&params.graph)
                .ok_or_else(|| format!("missing graph {}", params.graph))?;
            let rows = graph
                .iter()
                .map(|row| {
                    let sum = row.iter().sum::<f64>();
                    (0..params.n_components)
                        .map(|axis| sum * (axis + 1) as f64 + params.seed as f64)
                        .collect()
                })
                .collect();
            data.embeddings
                .insert(params.into.clone(), (Axis::Cells, rows));
            Ok(())
        }
        Plan::Dpt(node) => {
            // A stand-in order that depends on the graph and the map's rows.
            let params = node.params();
            let graph = data
                .graphs
                .get(&params.graph)
                .ok_or_else(|| format!("missing graph {}", params.graph))?;
            let (_, map) = data
                .embeddings
                .get(&params.embedding)
                .ok_or_else(|| format!("missing embedding {}", params.embedding))?;
            let values: Vec<f32> = graph
                .iter()
                .zip(map)
                .map(|(edges, row)| (edges.iter().sum::<f64>() + row[0]) as f32)
                .collect();
            data.cells
                .with_column(Column::new(params.into.as_str().into(), values))
                .unwrap();
            Ok(())
        }
        Plan::WeightedNeighbors(node) => {
            // A stand-in: the graphs join cells with equal first coordinates in both
            // embeddings, and a modality's weight is that coordinate.
            let params = node.params();
            let mut firsts: Vec<Vec<f64>> = Vec::new();
            for modality in &params.modalities {
                let (_, rows) = data
                    .embeddings
                    .get(&modality.embedding)
                    .ok_or_else(|| format!("missing embedding {}", modality.embedding))?;
                firsts.push(rows.iter().map(|row| row[0]).collect());
            }
            let n = data.cells.height();
            let graph: Vec<Vec<f64>> = (0..n)
                .map(|row| {
                    (0..n)
                        .map(|other| {
                            let same = firsts.iter().all(|first| first[row] == first[other]);
                            f64::from(same && row != other)
                        })
                        .collect()
                })
                .collect();
            for name in params.graph_names() {
                data.graphs.insert(name, graph.clone());
            }
            for (name, first) in params.weight_names().into_iter().zip(&firsts) {
                let values: Vec<f32> = first.iter().map(|value| *value as f32).collect();
                data.cells
                    .with_column(Column::new(name.as_str().into(), values))
                    .unwrap();
            }
            Ok(())
        }
        Plan::Tsne(node) => {
            // A stand-in layout: each cell's distance to the mean of the cells present.
            let params = node.params();
            let (_, rows) = data
                .embeddings
                .get(&params.embedding)
                .ok_or_else(|| format!("missing embedding {}", params.embedding))?;
            let n = rows.len().max(1) as f64;
            let mean = rows.iter().map(|row| row[0]).sum::<f64>() / n;
            let rows = rows
                .iter()
                .map(|row| {
                    (0..params.n_components)
                        .map(|axis| (row[0] - mean) * (axis + 1) as f64 + params.seed as f64)
                        .collect()
                })
                .collect();
            data.embeddings
                .insert(params.into.clone(), (Axis::Cells, rows));
            Ok(())
        }
        Plan::WithEmbedding(node) => {
            // Row r for the r-th cell present here.
            let params = node.params();
            let values: Vec<f64> = match &**params.values() {
                GivenValues::Float32(values) => values.iter().map(|&v| f64::from(v)).collect(),
                GivenValues::Float64(values) => values.clone(),
            };
            let width = usize::try_from(params.width()).unwrap();
            if values.len() != data.cells.height() * width {
                return Err(format!(
                    "with_embedding has {} rows for {} cells",
                    values.len() / width,
                    data.cells.height()
                ));
            }
            let rows = values.chunks(width).map(<[f64]>::to_vec).collect();
            data.embeddings
                .insert(params.name().to_owned(), (Axis::Cells, rows));
            Ok(())
        }
        Plan::HarmonyIntegrate(node) => {
            // A stand-in correction that depends on every cell present and its batch:
            // each row minus the mean of its batch's rows.
            let params = node.params();
            let (_, rows) = data
                .embeddings
                .get(&params.embedding)
                .ok_or_else(|| format!("missing embedding {}", params.embedding))?;
            let labels = data
                .cells
                .column(&params.key)
                .and_then(|column| column.cast(&DataType::String))
                .map_err(|error| error.to_string())?;
            let labels: Vec<Option<String>> = labels
                .str()
                .map_err(|error| error.to_string())?
                .iter()
                .map(|label| label.map(str::to_owned))
                .collect();
            if labels.iter().any(Option::is_none) {
                return Err("a cell has no batch".to_owned());
            }
            let mut means: BTreeMap<&Option<String>, (Vec<f64>, f64)> = BTreeMap::new();
            for (row, label) in rows.iter().zip(&labels) {
                let entry = means
                    .entry(label)
                    .or_insert_with(|| (vec![0.0; row.len()], 0.0));
                for (sum, value) in entry.0.iter_mut().zip(row) {
                    *sum += value;
                }
                entry.1 += 1.0;
            }
            let corrected = rows
                .iter()
                .zip(&labels)
                .map(|(row, label)| {
                    let (sum, count) = &means[label];
                    row.iter()
                        .zip(sum)
                        .map(|(value, sum)| value - sum / count)
                        .collect()
                })
                .collect();
            data.embeddings
                .insert(params.into.clone(), (Axis::Cells, corrected));
            Ok(())
        }
        Plan::Metacells(node) => {
            // A stand-in grouping that depends on every cell present: each cell's rank
            // by the sum of its used components, cut into `n_metacells` groups; the
            // centroid rows are the groups' means.
            let params = node.params();
            let (_, rows) = data
                .embeddings
                .get(&params.embedding)
                .ok_or_else(|| format!("missing embedding {}", params.embedding))?;
            let n = rows.len();
            let k = usize::try_from(params.n_metacells).unwrap();
            if k == 0 || k > n {
                return Err(format!("{k} metacells for {n} cells"));
            }
            let width = params.n_components.map_or(usize::MAX, |n| n as usize);
            let sums: Vec<f64> = rows
                .iter()
                .map(|row| row.iter().take(width).sum())
                .collect();
            let groups: Vec<usize> = (0..n)
                .map(|cell| {
                    let rank = (0..n)
                        .filter(|&other| {
                            sums[other] < sums[cell] || (sums[other] == sums[cell] && other < cell)
                        })
                        .count();
                    rank * k / n
                })
                .collect();
            let used = rows.first().map_or(0, |row| row.len().min(width));
            let mut means = vec![vec![0.0; used]; k];
            let mut counts = vec![0.0; k];
            for (row, &group) in rows.iter().zip(&groups) {
                counts[group] += 1.0;
                for (mean, value) in means[group].iter_mut().zip(row) {
                    *mean += value;
                }
            }
            for (mean, count) in means.iter_mut().zip(&counts) {
                for value in mean.iter_mut() {
                    *value /= count;
                }
            }
            let centroids = groups.iter().map(|&group| means[group].clone()).collect();
            let labels: Vec<String> = groups.iter().map(ToString::to_string).collect();
            data.cells
                .with_column(Column::new(params.into.as_str().into(), labels))
                .unwrap();
            data.embeddings.insert(
                cytoplex_plan::centroids_name(&params.into),
                (Axis::Cells, centroids),
            );
            Ok(())
        }
    }
}

/// A fused pass: the median of the first map's input (if it needs one), then each
/// cell's row through every map in turn; only `writes` are kept.
fn apply_fused(
    maps: &[MapElementwise],
    writes: &BTreeSet<String>,
    data: &mut Data,
) -> Result<(), String> {
    let first = maps.first().ok_or("an empty fused pass")?;
    let median = median_total(first, layer(data, first.layer())?);
    let n_cells = data.cells.height();
    let mut kept: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for cell in 0..n_cells {
        let mut pass: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for map in maps {
            let input = match pass.get(map.layer()) {
                Some(row) => row.clone(),
                None => layer(data, map.layer())?[cell].clone(),
            };
            let median = if std::ptr::eq(map, first) {
                median
            } else {
                None
            };
            pass.insert(map.output_layer(), map_row(map, &input, median));
        }
        for name in writes {
            let row = pass
                .remove(name.as_str())
                .ok_or("a kept layer no map writes")?;
            kept.entry(name.clone()).or_default().push(row);
        }
    }
    for name in writes {
        data.layers
            .insert(name.clone(), kept.remove(name).unwrap_or_default());
    }
    Ok(())
}

fn layer<'a>(data: &'a Data, name: &str) -> Result<&'a Vec<Vec<f64>>, String> {
    data.layers
        .get(name)
        .ok_or_else(|| format!("missing layer {name}"))
}

/// The median cell total of `input` over the cells with a non-zero total (scanpy's
/// `normalize_total(target_sum=None)`, as the executor computes it, 6.2), when `map`
/// scales to it.
fn median_total(map: &MapElementwise, input: &[Vec<f64>]) -> Option<f64> {
    if !matches!(map.op(), ElementwiseOp::NormalizeTotal { target_sum: None }) {
        return None;
    }
    let mut totals: Vec<f64> = input
        .iter()
        .map(|row| row.iter().sum::<f64>())
        .filter(|total| *total > 0.0)
        .collect();
    totals.sort_by(f64::total_cmp);
    let n = totals.len();
    Some(match n {
        0 => 0.0,
        _ if n % 2 == 1 => totals[n / 2],
        _ => (totals[n / 2 - 1] + totals[n / 2]) / 2.0,
    })
}

/// One cell's row through `map`, each value rounded to the `float32` a map writes (its
/// logical dtype, as the executor stores it; 5.8 compares the two).
fn map_row(map: &MapElementwise, row: &[f64], median: Option<f64>) -> Vec<f64> {
    map_row_f64(map, row, median)
        .into_iter()
        .map(|value| f64::from(value as f32))
        .collect()
}

fn map_row_f64(map: &MapElementwise, row: &[f64], median: Option<f64>) -> Vec<f64> {
    match map.op() {
        ElementwiseOp::Log1p => row.iter().map(|value| value.ln_1p()).collect(),
        ElementwiseOp::NormalizeTotal { target_sum } => {
            let target = target_sum.or(median).unwrap_or(0.0);
            let total: f64 = row.iter().sum();
            row.iter()
                .map(|value| {
                    if total == 0.0 {
                        0.0
                    } else {
                        value * target / total
                    }
                })
                .collect()
        }
    }
}

fn cross_cell(op: &CrossCellOp, data: &mut Data) -> Result<(), String> {
    match op {
        CrossCellOp::Scale {
            layer: name,
            into,
            zero_center,
            max_value,
        } => {
            let input = layer(data, name)?;
            let (means, variances) = feature_moments(input, data.features.height());
            let rows = input
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .map(|(feature, value)| {
                            let std = variances[feature].sqrt();
                            let centred = if *zero_center {
                                value - means[feature]
                            } else {
                                *value
                            };
                            let scaled = if std == 0.0 { 0.0 } else { centred / std };
                            max_value.map_or(scaled, |max| scaled.min(max))
                        })
                        .collect()
                })
                .collect();
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::NormalizePearsonResiduals {
            layer: name,
            into,
            residuals,
        } => {
            let input = layer(data, name)?;
            let total = |values: &[f64]| values.iter().sum::<f64>();
            let features: Vec<f64> = (0..data.features.height())
                .map(|feature| input.iter().map(|row| row[feature]).sum())
                .collect();
            let clip = residuals.clip.unwrap_or((input.len() as f64).sqrt());
            let rows = input
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(&features)
                        .map(|(value, feature)| {
                            let mu = feature * total(row) / total(&features);
                            if mu > 0.0 {
                                let deviation = (mu + mu * mu / residuals.theta).sqrt();
                                ((value - mu) / deviation).clamp(-clip, clip)
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect();
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::RegressOut {
            layer: name,
            into,
            regressors,
        } => {
            // One key is enough for these tests: a category's means, or a line.
            let [key] = regressors.keys.as_slice() else {
                return Err("the model regresses out one key".to_owned());
            };
            let input = layer(data, name)?;
            let n_features = data.features.height();
            let column = data.cells.column(key).map_err(|error| error.to_string())?;
            let rows = if regressors.categorical {
                let text = column
                    .cast(&DataType::String)
                    .map_err(|error| error.to_string())?;
                let text = text.str().map_err(|error| error.to_string())?;
                let labels: Vec<Option<&str>> = text.iter().collect();
                (input.iter().zip(&labels))
                    .map(|(row, label)| {
                        let group: Vec<Vec<f64>> = (input.iter().zip(&labels))
                            .filter(|(_, other)| *other == label)
                            .map(|(row, _)| row.clone())
                            .collect();
                        let (means, _) = feature_moments(&group, n_features);
                        row.iter()
                            .zip(means)
                            .map(|(value, mean)| value - mean)
                            .collect()
                    })
                    .collect()
            } else {
                let column = column
                    .cast(&DataType::Float64)
                    .map_err(|error| error.to_string())?;
                let x: Vec<f64> = (column.f64().map_err(|error| error.to_string())?.iter())
                    .map(|value| value.ok_or("a null regressor"))
                    .collect::<Result<_, _>>()?;
                let mean = x.iter().sum::<f64>() / x.len() as f64;
                let spread: f64 = x.iter().map(|x| (x - mean).powi(2)).sum();
                let (means, _) = feature_moments(input, n_features);
                let slope = |feature: usize| {
                    let product: f64 = (input.iter().zip(&x))
                        .map(|(row, x)| (x - mean) * row[feature])
                        .sum();
                    if spread > 0.0 { product / spread } else { 0.0 }
                };
                (input.iter().zip(&x))
                    .map(|(row, x)| {
                        (0..n_features)
                            .map(|f| row[f] - means[f] - slope(f) * (x - mean))
                            .collect()
                    })
                    .collect()
            };
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::DownsampleCounts {
            layer: name,
            into,
            target,
            ..
        } => {
            // A stand-in draw: at most the target of each cell, or what the cells before
            // leave of the matrix's.
            let mut left = match target {
                CountTarget::PerCell(_) => f64::INFINITY,
                CountTarget::Total(counts) => *counts as f64,
            };
            let rows = layer(data, name)?
                .iter()
                .map(|row| {
                    let mut of_cell = match target {
                        CountTarget::PerCell(counts) => *counts as f64,
                        CountTarget::Total(_) => left,
                    };
                    row.iter()
                        .map(|value| {
                            let kept = value.min(of_cell);
                            of_cell -= kept;
                            left -= kept;
                            kept
                        })
                        .collect()
                })
                .collect();
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::NormalizeClr {
            layer: name,
            into,
            per,
        } => {
            // A random chain may give a negative value, which the executor refuses: 0 here.
            let input = layer(data, name)?;
            let mean = |values: &mut dyn Iterator<Item = f64>, n: usize| {
                (values.map(|value| value.max(0.0).ln_1p()).sum::<f64>() / n as f64).exp()
            };
            let n_features = data.features.height();
            let of_feature: Vec<f64> = (0..n_features)
                .map(|feature| mean(&mut input.iter().map(|row| row[feature]), input.len()))
                .collect();
            let rows = input
                .iter()
                .map(|row| {
                    let of_cell = mean(&mut row.iter().copied(), n_features);
                    (row.iter().zip(&of_feature))
                        .map(|(value, of_feature)| {
                            let mean = match per {
                                ClrPer::Cell => of_cell,
                                ClrPer::Feature => *of_feature,
                            };
                            (value.max(0.0) / mean).ln_1p()
                        })
                        .collect()
                })
                .collect();
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::NormalizeDsb {
            layer: name,
            into,
            params,
        } => {
            // The scaled values, less a stand-in for the noise that is of the same values:
            // the mean of the cell and of the controls, times that of the feature.
            let input = layer(data, name)?;
            let ids = ids(&data.features, "feature_id");
            let place = |id: &String| params.feature_ids.iter().position(|found| found == id);
            let mut rows: Vec<Vec<f64>> = (input.iter())
                .map(|row| {
                    (row.iter().zip(&ids))
                        .map(|(value, id)| {
                            let place = place(id).ok_or("a feature without background")?;
                            let log = (value.max(0.0) + DSB_PSEUDOCOUNT).ln();
                            Ok((log - params.means[place]) / params.stds[place])
                        })
                        .collect::<Result<_, String>>()
                })
                .collect::<Result<_, String>>()?;
            if params.denoise {
                let controls: Vec<usize> = (params.isotype_controls.iter())
                    .map(|control| ids.iter().position(|id| id == control))
                    .collect::<Option<_>>()
                    .ok_or("a filter removed an isotype control")?;
                let means: Vec<f64> = (0..ids.len())
                    .map(|feature| {
                        rows.iter().map(|row| row[feature]).sum::<f64>() / rows.len() as f64
                    })
                    .collect();
                for row in &mut rows {
                    let noise = row.iter().sum::<f64>() / row.len() as f64
                        + controls.iter().map(|&control| row[control]).sum::<f64>();
                    for (value, mean) in row.iter_mut().zip(&means) {
                        *value -= noise * mean;
                    }
                }
            }
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::Tfidf {
            layer: name,
            into,
            weights,
        } => {
            let input = layer(data, name)?;
            let log = |value: f64, log: bool| if log { value.ln_1p() } else { value };
            let features: Vec<f64> = (0..data.features.height())
                .map(|feature| input.iter().map(|row| row[feature]).sum())
                .collect();
            let rows = input
                .iter()
                .map(|row| {
                    let total: f64 = row.iter().sum();
                    row.iter()
                        .zip(&features)
                        .map(|(value, feature)| {
                            if *value == 0.0 {
                                return 0.0;
                            }
                            let tf = log(value / total * weights.scale_factor, weights.log_tf);
                            let idf = log(input.len() as f64 / feature, weights.log_idf);
                            log(tf * idf, weights.log_tfidf)
                        })
                        .collect()
                })
                .collect();
            data.layers.insert(into.clone(), rows);
        }
        CrossCellOp::HighlyVariableGenes {
            layer: name,
            flavor,
            n_top_genes,
            batch_key,
            ..
        } => {
            let (means, variances) = feature_moments(layer(data, name)?, data.features.height());
            let n_features = means.len();
            let n_top = n_top_genes.map_or(n_features / 2, |n| n as usize);
            let rank: Vec<usize> = (0..n_features)
                .map(|feature| {
                    (0..n_features)
                        .filter(|&other| {
                            variances[other] > variances[feature]
                                || (variances[other] == variances[feature] && other < feature)
                        })
                        .count()
                })
                .collect();
            let n_batches = match batch_key {
                Some(key) => {
                    let column = data.cells.column(key).map_err(|error| error.to_string())?;
                    let values: BTreeSet<String> = column
                        .as_materialized_series()
                        .iter()
                        .filter(|value| !value.is_null())
                        .map(|value| format!("{value}"))
                        .collect();
                    values.len() as i64
                }
                None => 0,
            };
            for column in hvg_columns(*flavor, batch_key.is_some()) {
                let name = column.name.as_str();
                let values: Column = match name {
                    "highly_variable" | "highly_variable_intersection" => Column::new(
                        name.into(),
                        rank.iter().map(|rank| *rank < n_top).collect::<Vec<_>>(),
                    ),
                    "highly_variable_nbatches" => {
                        Column::new(name.into(), vec![n_batches; n_features])
                    }
                    "highly_variable_rank" => Column::new(
                        name.into(),
                        rank.iter().map(|rank| *rank as f64).collect::<Vec<_>>(),
                    ),
                    "means" => Column::new(name.into(), means.clone()),
                    "dispersions" | "variances" => Column::new(name.into(), variances.clone()),
                    _ => Column::new(
                        name.into(),
                        means
                            .iter()
                            .zip(&variances)
                            .map(|(mean, variance)| variance / (mean + 1.0))
                            .collect::<Vec<_>>(),
                    ),
                };
                data.features.with_column(values).unwrap();
            }
        }
        CrossCellOp::Pca {
            layer: name,
            into,
            n_components,
            ..
        } => {
            let input = layer(data, name)?;
            let (means, _) = feature_moments(input, data.features.height());
            let n_features = means.len();
            let limit = input.len().min(n_features) as u64;
            let width = pca_components(*n_components, limit) as usize;
            let embedding = input
                .iter()
                .map(|row| {
                    (0..width)
                        .map(|component| match n_features {
                            0 => 0.0,
                            _ => {
                                (row[component % n_features] - means[component % n_features])
                                    * (component + 1) as f64
                            }
                        })
                        .collect()
                })
                .collect();
            let loadings = means
                .iter()
                .map(|mean| {
                    (0..width)
                        .map(|component| mean * (component + 1) as f64)
                        .collect()
                })
                .collect();
            data.embeddings
                .insert(into.clone(), (Axis::Cells, embedding));
            data.embeddings
                .insert(loadings_name(into), (Axis::Features, loadings));
        }
        CrossCellOp::Lsi {
            layer: name,
            into,
            n_components,
            output,
            ..
        } => {
            // A stand-in, as for `Pca`: values of the right shape, not centred.
            let input = layer(data, name)?;
            let n_features = data.features.height();
            let limit = input.len().min(n_features) as u64;
            let width = pca_components(*n_components, limit);
            let components = output.dropped()..width;
            let embedding = input
                .iter()
                .map(|row| {
                    components
                        .clone()
                        .map(|component| match n_features {
                            0 => 0.0,
                            _ => row[component as usize % n_features] * (component + 1) as f64,
                        })
                        .collect()
                })
                .collect();
            let loadings = (0..n_features)
                .map(|feature| {
                    let total: f64 = input.iter().map(|row| row[feature]).sum();
                    components
                        .clone()
                        .map(|component| total * (component + 1) as f64)
                        .collect()
                })
                .collect();
            data.embeddings
                .insert(into.clone(), (Axis::Cells, embedding));
            data.embeddings
                .insert(loadings_name(into), (Axis::Features, loadings));
        }
        CrossCellOp::Scrublet {
            layer: name,
            params,
        } => {
            // A stand-in: each cell's total times the expected rate, called above the
            // threshold (0 when automatic).
            let scores: Vec<f64> = layer(data, name)?
                .iter()
                .map(|row| row.iter().sum::<f64>() * params.expected_doublet_rate)
                .collect();
            let threshold = params.threshold.unwrap_or(0.0);
            let calls: Vec<bool> = scores.iter().map(|score| *score > threshold).collect();
            data.cells
                .with_column(Column::new(params.score_into.as_str().into(), scores))
                .unwrap();
            data.cells
                .with_column(Column::new(params.predicted_into.as_str().into(), calls))
                .unwrap();
        }
        CrossCellOp::ScoreGenes {
            layer: name,
            params,
        } => {
            // A stand-in: each cell's total times the genes listed.
            let scores: Vec<f64> = layer(data, name)?
                .iter()
                .map(|row| row.iter().sum::<f64>() * params.gene_list.len() as f64)
                .collect();
            data.cells
                .with_column(Column::new(params.into.as_str().into(), scores))
                .unwrap();
        }
        CrossCellOp::AnnotateCellTypes {
            layer: name,
            params,
        } => {
            // A stand-in: the first type for every cell, its total as every number.
            let totals: Vec<f64> = layer(data, name)?
                .iter()
                .map(|row| row.iter().sum::<f64>())
                .collect();
            for column in params.columns() {
                let name = column.name.as_str().into();
                let values = match column.dtype {
                    ColumnDtype::Float64 => Column::new(name, &totals),
                    _ => Column::new(
                        name,
                        vec![params.model.cell_types[0].as_str(); totals.len()],
                    ),
                };
                data.cells.with_column(values).unwrap();
            }
        }
        CrossCellOp::TransferLabels {
            layer: name,
            params,
        } => {
            // A stand-in: the first label, each cell's total as every coordinate.
            let totals: Vec<f64> = layer(data, name)?
                .iter()
                .map(|row| row.iter().sum::<f64>())
                .collect();
            let width = params.reference.width as usize;
            let rows = totals.iter().map(|&total| vec![total; width]).collect();
            data.embeddings
                .insert(params.embedding_into.clone(), (Axis::Cells, rows));
            let labels = vec![params.reference.categories[0].as_str(); totals.len()];
            let confidence: Vec<f32> = totals.iter().map(|&total| total as f32).collect();
            for column in [
                Column::new(params.into.as_str().into(), labels),
                Column::new(params.confidence_into().as_str().into(), confidence),
            ] {
                data.cells.with_column(column).unwrap();
            }
        }
        CrossCellOp::VelocityMoments { params } => {
            let graph = data.graphs[&params.graph].clone();
            let mut means = Vec::new();
            for name in [&params.spliced, &params.unspliced] {
                let rows = layer(data, name)?;
                let mean = |cell: usize, feature: usize| {
                    let neighbours: Vec<f64> = (0..rows.len())
                        .filter(|&other| other == cell || graph[cell][other] > 0.0)
                        .map(|other| rows[other][feature])
                        .collect();
                    neighbours.iter().sum::<f64>() / neighbours.len() as f64
                };
                let n_features = data.features.height();
                means.push(
                    (0..rows.len())
                        .map(|cell| (0..n_features).map(|feature| mean(cell, feature)).collect())
                        .collect::<Vec<Vec<f64>>>(),
                );
            }
            for (into, rows) in params.layers_into().into_iter().zip(means) {
                data.layers.insert(into.to_owned(), rows);
            }
        }
        CrossCellOp::Velocity { params } => {
            // A line on every cell, whatever the percentile; every column is its slope.
            let (s, u) = (
                layer(data, &params.spliced)?.clone(),
                layer(data, &params.unspliced)?.clone(),
            );
            let gamma: Vec<f64> = (0..data.features.height())
                .map(|feature| {
                    let sum = |left: &[Vec<f64>]| -> f64 {
                        (left.iter().zip(&s))
                            .map(|(left, s)| left[feature] * s[feature])
                            .sum()
                    };
                    if sum(&s) > 0.0 {
                        sum(&u) / sum(&s)
                    } else {
                        0.0
                    }
                })
                .collect();
            let rows = (s.iter().zip(&u))
                .map(|(s, u)| {
                    (s.iter().zip(u).zip(&gamma))
                        .map(|((s, u), gamma)| u - gamma * s)
                        .collect()
                })
                .collect();
            data.layers.insert(params.into.clone(), rows);
            let genes: Vec<bool> = gamma
                .iter()
                .map(|&gamma| gamma > params.min_ratio)
                .collect();
            let [gamma_name, r2_name, genes_name] = velocity_columns(&params.into);
            for column in [
                Column::new(gamma_name.as_str().into(), gamma.clone()),
                Column::new(r2_name.as_str().into(), gamma),
                Column::new(genes_name.as_str().into(), genes),
            ] {
                data.features.with_column(column).unwrap();
            }
        }
        CrossCellOp::RemoveAmbient {
            layer: name,
            into,
            params,
        } => {
            // A stand-in: every value less the fraction.
            let fraction = params.contamination.unwrap_or(0.25);
            let rows = layer(data, name)?;
            let corrected: Vec<Vec<f64>> = rows
                .iter()
                .map(|row| row.iter().map(|value| value * (1.0 - fraction)).collect())
                .collect();
            let fractions = vec![fraction; corrected.len()];
            data.layers.insert(into.clone(), corrected);
            data.cells
                .with_column(Column::new(
                    params.contamination_into.as_str().into(),
                    fractions,
                ))
                .unwrap();
        }
        CrossCellOp::ScoreGeneSets {
            layer: name,
            params,
        } => {
            // A stand-in: each cell's total times the place of the set.
            let totals: Vec<f64> = layer(data, name)?
                .iter()
                .map(|row| row.iter().sum::<f64>())
                .collect();
            for (place, column) in params.columns().into_iter().enumerate() {
                let scores: Vec<f64> = totals
                    .iter()
                    .map(|total| total * (place + 1) as f64)
                    .collect();
                data.cells
                    .with_column(Column::new(column.name.as_str().into(), scores))
                    .unwrap();
            }
        }
    }
    Ok(())
}

/// Each feature's mean and (population) variance over the cells.
fn feature_moments(input: &[Vec<f64>], n_features: usize) -> (Vec<f64>, Vec<f64>) {
    let n_cells = input.len() as f64;
    let means: Vec<f64> = (0..n_features)
        .map(|feature| input.iter().map(|row| row[feature]).sum::<f64>() / n_cells)
        .collect();
    let variances = (0..n_features)
        .map(|feature| {
            input
                .iter()
                .map(|row| (row[feature] - means[feature]).powi(2))
                .sum::<f64>()
                / n_cells
        })
        .collect();
    (means, variances)
}

fn positions(have: &[String], wanted: &[String]) -> Result<Vec<usize>, String> {
    wanted
        .iter()
        .map(|id| {
            have.iter()
                .position(|candidate| candidate == id)
                .ok_or_else(|| format!("no row {id}"))
        })
        .collect()
}

fn mask(values: &Series) -> Result<Vec<usize>, String> {
    let values = values.bool().map_err(|error| error.to_string())?;
    Ok((0..values.len())
        .filter(|row| values.get(*row) == Some(true))
        .collect())
}

fn take(frame: &DataFrame, rows: &[usize]) -> DataFrame {
    let indices: Vec<IdxSize> = rows.iter().map(|row| *row as IdxSize).collect();
    frame
        .take(&IdxCa::from_vec("index".into(), indices))
        .unwrap()
}

fn select_cells(data: &mut Data, rows: &[usize]) {
    data.cells = take(&data.cells, rows);
    let pick = |matrix: &Vec<Vec<f64>>| {
        rows.iter()
            .map(|row| matrix[*row].clone())
            .collect::<Vec<_>>()
    };
    for matrix in data.layers.values_mut() {
        *matrix = pick(matrix);
    }
    for (axis, matrix) in data.embeddings.values_mut() {
        if *axis == Axis::Cells {
            *matrix = pick(matrix);
        }
    }
    for matrix in data.graphs.values_mut() {
        *matrix = pick(matrix)
            .into_iter()
            .map(|row| rows.iter().map(|column| row[*column]).collect())
            .collect();
    }
}

fn select_features(data: &mut Data, columns: &[usize]) {
    data.features = take(&data.features, columns);
    for matrix in data.layers.values_mut() {
        for row in matrix.iter_mut() {
            *row = columns.iter().map(|column| row[*column]).collect();
        }
    }
    for (axis, matrix) in data.embeddings.values_mut() {
        if *axis == Axis::Features {
            *matrix = columns
                .iter()
                .map(|column| matrix[*column].clone())
                .collect();
        }
    }
}

/// The values of a resolved expression over its table's rows. Non-column leaves become
/// stand-in columns of their values.
fn evaluate<A: ExprAxis>(expr: &Expr<A>, data: &Data) -> Result<Series, String> {
    let mut frame = match A::AXIS {
        Axis::Cells => data.cells.clone(),
        Axis::Features => data.features.clone(),
    };
    let mut leaves: BTreeMap<String, String> = BTreeMap::new();
    let mut stack = vec![expr.node().as_ref()];
    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Source(Source::Column { name }) => {
                if frame.column(name).is_err() {
                    return Err(format!("missing column {name}"));
                }
            }
            ExprNode::Source(source) => {
                let key = format!("{source:?}");
                if !leaves.contains_key(&key) {
                    let name = format!("__leaf{}", leaves.len());
                    let values = leaf_values(source, A::AXIS, data)?;
                    frame
                        .with_column(Column::new(name.as_str().into(), values))
                        .unwrap();
                    leaves.insert(key, name);
                }
            }
            ExprNode::Literal(_) => {}
            ExprNode::Binary { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            ExprNode::Not(input)
            | ExprNode::Str { input, .. }
            | ExprNode::Null { input, .. }
            | ExprNode::Log1p(input)
            | ExprNode::IsIn { input, .. }
            | ExprNode::Replace { input, .. } => {
                stack.push(input);
            }
        }
    }
    let lowered = expr
        .node()
        .to_polars_with(&|source| match source {
            Source::Column { name } => Some(col(name.as_str())),
            other => leaves
                .get(&format!("{other:?}"))
                .map(|name| col(name.as_str())),
        })
        .ok_or("expression does not lower")?;
    let result = frame
        .lazy()
        .with_column(lowered.alias("__value"))
        .collect()
        .map_err(|error| error.to_string())?;
    Ok(result
        .column("__value")
        .unwrap()
        .as_materialized_series()
        .clone())
}

fn leaf_values(source: &Source, axis: Axis, data: &Data) -> Result<Vec<f64>, String> {
    let feature_ids = ids(&data.features, "feature_id");
    let cell_ids = ids(&data.cells, "cell_id");
    match (source, axis) {
        (
            Source::FeatureValues {
                layer: Some(name),
                feature_id,
            },
            Axis::Cells,
        ) => {
            let feature = positions(&feature_ids, std::slice::from_ref(feature_id))?[0];
            Ok(layer(data, name)?.iter().map(|row| row[feature]).collect())
        }
        (
            Source::CellValues {
                layer: Some(name),
                cell_id,
            },
            Axis::Features,
        ) => {
            let cell = positions(&cell_ids, std::slice::from_ref(cell_id))?[0];
            Ok(layer(data, name)?[cell].clone())
        }
        // Per-feature QC metrics over the cells present (task 6.13), as scanpy's
        // `calculate_qc_metrics` per feature.
        (
            Source::FeatureQc {
                layer: Some(name),
                metric,
            },
            Axis::Features,
        ) => {
            let rows = layer(data, name)?;
            let cells = rows.len() as f64;
            Ok((0..feature_ids.len())
                .map(|feature| {
                    let detected = rows.iter().filter(|row| row[feature] != 0.0).count() as f64;
                    let total: f64 = rows.iter().map(|row| row[feature]).sum();
                    match metric {
                        FeatureQcMetric::CellsDetected => detected,
                        FeatureQcMetric::TotalCounts => total,
                        FeatureQcMetric::MeanCounts => total / cells,
                        FeatureQcMetric::PercentDropout => (1.0 - detected / cells) * 100.0,
                    }
                })
                .collect())
        }
        (Source::Embedding { name, component }, _) => {
            let (_, rows) = data
                .embeddings
                .get(name)
                .ok_or_else(|| format!("missing embedding {name}"))?;
            rows.iter()
                .map(|row| {
                    row.get(*component as usize)
                        .copied()
                        .ok_or_else(|| format!("no component {component}"))
                })
                .collect()
        }
        (Source::Recompute { name }, Axis::Cells) => {
            let lineage = data
                .lineage
                .get(name)
                .ok_or_else(|| format!("no lineage for {name}"))?;
            Ok(layer(data, lineage)?
                .iter()
                .map(|row| row.iter().sum())
                .collect())
        }
        (other, _) => Err(format!("unexpected leaf {other:?}")),
    }
}
