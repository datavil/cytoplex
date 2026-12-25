//! PAGA (issue #44): how strongly the groups of cells are connected in a cell graph, as
//! scanpy's `tl.paga` (model v1.2).
//!
//! Does: count the graph's edges within and between the groups of a label column, divide
//! the edges between two groups by the number expected if every group's edges ended at
//! random cells (at most 1), and mark the tree (a forest, for a graph in separate parts)
//! of the strongest connections. One row per connected pair of groups; the counts are
//! exact integers, so the numbers are scanpy's to the last bit.
//! A cell without a label (null, or NaN) is left out with its edges, as if it had been
//! filtered away.
//! Does not: read the graph (cytoplex-py does), use its weights (nor does scanpy), or orient
//! the edges by RNA velocity.

use cytoplex_error::CytoplexError;
use polars::prelude::{Column, DataFrame, DataType, IntoColumn, NamedFrom, Series, StringChunked};

use crate::group_labels::{LabelCodes, LabelOrder};

/// The columns of [`paga`]'s frame, in order.
pub const PAGA_COLUMNS: [&str; 6] = [
    "group",
    "other_group",
    "connectivity",
    "n_edges",
    "expected_n_edges",
    "in_tree",
];

/// The group of a cell without a label.
const NO_GROUP: u32 = u32::MAX;

/// Two connected groups, `first` before `second` in the groups' order.
#[derive(Debug, Clone, PartialEq)]
struct Connection {
    first: u32,
    second: u32,
    n_edges: u64,
    expected: f64,
    connectivity: f64,
    in_tree: bool,
}

/// The connected pairs of groups of the cell graph `indptr`, `indices` (CSR, one row per
/// cell), whose cells' groups are the values of `labels`: [`PAGA_COLUMNS`], the pairs in
/// the groups' order (an `Enum`'s categories, numbers by value, else as text).
///
/// # Errors
/// `CP-E215` if no cell has a label; `CP-E113` if the labels cannot be read as text or are
/// not one per cell.
pub fn paga(indptr: &[u64], indices: &[u32], labels: &Column) -> Result<DataFrame, CytoplexError> {
    let (names, groups) = groups(labels, indptr.len().saturating_sub(1))?;
    let mut connections = connections(indptr, indices, &groups, names.len());
    mark_tree(&mut connections, names.len());
    frame(&names, &connections).map_err(|error| corrupt(labels, &error.to_string()))
}

fn corrupt(labels: &Column, problem: &str) -> CytoplexError {
    CytoplexError::CorruptTable {
        path: "cells.parquet".to_owned(),
        problem: format!("column '{}': {problem}", labels.name()),
    }
}

/// The groups in order, and each cell's position among them ([`NO_GROUP`] for none).
fn groups(labels: &Column, n_cells: usize) -> Result<(Vec<String>, Vec<u32>), CytoplexError> {
    let series = labels.as_materialized_series();
    let order = LabelOrder::of(series.dtype());
    let missing = match series.dtype() {
        DataType::Float32 | DataType::Float64 => Some(
            series
                .is_nan()
                .map_err(|error| corrupt(labels, &error.to_string()))?,
        ),
        _ => None,
    };
    let text = series
        .cast(&DataType::String)
        .map_err(|error| corrupt(labels, &error.to_string()))?;
    let text: &StringChunked = text
        .str()
        .map_err(|error| corrupt(labels, &error.to_string()))?;
    if text.len() != n_cells {
        let problem = format!("{} values for a graph of {n_cells} cells", text.len());
        return Err(corrupt(labels, &problem));
    }
    let mut codes = LabelCodes::default();
    let mut groups: Vec<u32> = text
        .iter()
        .map(|label| label.map_or(NO_GROUP, |label| codes.code(label)))
        .collect();
    if let Some(missing) = missing {
        for (group, missing) in groups.iter_mut().zip(missing.iter()) {
            if missing == Some(true) {
                *group = NO_GROUP;
            }
        }
    }
    // A code no cell kept (NaN's) is no group.
    let mut kept = vec![false; codes.labels().len()];
    for &group in groups.iter().filter(|&&group| group != NO_GROUP) {
        kept[group as usize] = true;
    }
    let mut sorted: Vec<u32> = (0..codes.labels().len() as u32)
        .filter(|&code| kept[code as usize])
        .collect();
    if sorted.is_empty() {
        return Err(CytoplexError::InvalidArgument {
            function: "paga".to_owned(),
            parameter: "by".to_owned(),
            value: format!("'{}'", labels.name()),
            problem: "no cell has a label in it".to_owned(),
            accepted: "a cell column with a label for the cells to group".to_owned(),
        });
    }
    let names = codes.labels();
    sorted.sort_by(|&a, &b| order.compare(&names[a as usize], &names[b as usize]));
    let mut position = vec![NO_GROUP; names.len()];
    for (rank, &code) in sorted.iter().enumerate() {
        position[code as usize] = rank as u32;
    }
    for group in &mut groups {
        if *group != NO_GROUP {
            *group = position[*group as usize];
        }
    }
    let names = sorted
        .iter()
        .map(|&code| names[code as usize].clone())
        .collect();
    Ok((names, groups))
}

/// The connected pairs of the `n_groups` groups, in order.
fn connections(
    indptr: &[u64],
    indices: &[u32],
    groups: &[u32],
    n_groups: usize,
) -> Vec<Connection> {
    // The cells sorted by group, so that one row of counts serves every group.
    let mut sizes = vec![0_u64; n_groups];
    let mut starts = vec![0_usize; n_groups + 1];
    for &group in groups.iter().filter(|&&group| group != NO_GROUP) {
        sizes[group as usize] += 1;
        starts[group as usize + 1] += 1;
    }
    for group in 0..n_groups {
        starts[group + 1] += starts[group];
    }
    let mut cells = vec![0_u32; starts[n_groups]];
    let mut next = starts.clone();
    for (cell, &group) in groups.iter().enumerate() {
        if group != NO_GROUP {
            cells[next[group as usize]] = cell as u32;
            next[group as usize] += 1;
        }
    }
    // The edges that leave each group's cells, and the directed counts between groups.
    let mut leaving = vec![0_u64; n_groups];
    let mut pairs: Vec<(u32, u32, u64)> = Vec::new();
    let mut counts = vec![0_u64; n_groups];
    let mut touched: Vec<u32> = Vec::new();
    for group in 0..n_groups {
        for &cell in &cells[starts[group]..starts[group + 1]] {
            let edges = indptr[cell as usize] as usize..indptr[cell as usize + 1] as usize;
            for &target in &indices[edges] {
                let other = groups[target as usize];
                if other == NO_GROUP {
                    continue;
                }
                if counts[other as usize] == 0 {
                    touched.push(other);
                }
                counts[other as usize] += 1;
            }
        }
        for other in touched.drain(..) {
            let count = std::mem::take(&mut counts[other as usize]);
            leaving[group] += count;
            let group = group as u32;
            if other != group {
                pairs.push((group.min(other), group.max(other), count));
            }
        }
    }
    pairs.sort_unstable();
    let others = (cells.len() as u64).saturating_sub(1) as f64;
    pairs
        .chunk_by(|left, right| (left.0, left.1) == (right.0, right.1))
        .map(|pair| {
            let (first, second) = (pair[0].0, pair[0].1);
            let n_edges: u64 = pair.iter().map(|entry| entry.2).sum();
            let (a, b) = (first as usize, second as usize);
            // Both groups hold a cell and one of them an edge: above 0.
            let expected = (leaving[a] * sizes[b] + leaving[b] * sizes[a]) as f64 / others;
            Connection {
                first,
                second,
                n_edges,
                expected,
                connectivity: (n_edges as f64 / expected).min(1.0),
                in_tree: false,
            }
        })
        .collect()
}

/// Mark the pairs of the spanning forest that costs least, a pair costing 1 over its
/// connectivity: the strongest pairs that close no circle, of equal ones the first.
fn mark_tree(connections: &mut [Connection], n_groups: usize) {
    let mut order: Vec<usize> = (0..connections.len()).collect();
    // Stable: equal pairs stay in the groups' order.
    order.sort_by(|&a, &b| {
        connections[b]
            .connectivity
            .total_cmp(&connections[a].connectivity)
    });
    let mut parents: Vec<u32> = (0..n_groups as u32).collect();
    for index in order {
        let connection = &mut connections[index];
        let first = root(&mut parents, connection.first);
        let second = root(&mut parents, connection.second);
        if first != second {
            parents[first as usize] = second;
            connection.in_tree = true;
        }
    }
}

/// The group that stands for the part of the forest `group` is in (paths halved).
fn root(parents: &mut [u32], mut group: u32) -> u32 {
    while parents[group as usize] != group {
        let above = parents[parents[group as usize] as usize];
        parents[group as usize] = above;
        group = above;
    }
    group
}

fn frame(
    names: &[String],
    connections: &[Connection],
) -> Result<DataFrame, polars::prelude::PolarsError> {
    let text = |group: fn(&Connection) -> u32| -> Vec<&str> {
        connections
            .iter()
            .map(|connection| names[group(connection) as usize].as_str())
            .collect()
    };
    let float =
        |value: fn(&Connection) -> f64| -> Vec<f64> { connections.iter().map(value).collect() };
    let n_edges: Vec<u64> = connections.iter().map(|pair| pair.n_edges).collect();
    let in_tree: Vec<bool> = connections.iter().map(|pair| pair.in_tree).collect();
    let [group, other, connectivity, edges, expected, tree] =
        PAGA_COLUMNS.map(polars::prelude::PlSmallStr::from_static);
    DataFrame::new(
        connections.len(),
        vec![
            Series::new(group, text(|pair| pair.first)).into_column(),
            Series::new(other, text(|pair| pair.second)).into_column(),
            Series::new(connectivity, float(|pair| pair.connectivity)).into_column(),
            Series::new(edges, n_edges).into_column(),
            Series::new(expected, float(|pair| pair.expected)).into_column(),
            Series::new(tree, in_tree).into_column(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells 0 and 1 (`b`), 2 and 3 (`a`), 4 (`c`), 5 (no label).
    fn labels() -> Column {
        let labels = [Some("b"), Some("b"), Some("a"), Some("a"), Some("c"), None];
        Series::new("by".into(), labels).into_column()
    }

    #[test]
    fn the_connections_of_a_small_graph() {
        // 0 -> 1, 2; 1 -> 0, 5; 2 -> 3, 0; 3 -> 2, 4; 4 -> 3; 5 -> 0.
        let indptr = [0, 2, 4, 6, 8, 9, 10];
        let indices = [1, 2, 0, 5, 3, 0, 2, 4, 3, 0];
        let (names, groups) = groups(&labels(), 6).unwrap();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(groups, [1, 1, 0, 0, 2, NO_GROUP]);
        let mut found = connections(&indptr, &indices, &groups, 3);
        mark_tree(&mut found, 3);
        // Edges leaving a: 4, b: 3 (that to cell 5 is left out), c: 1; 5 labelled cells.
        let pair = |first, second, n_edges: u64, expected: f64| Connection {
            first,
            second,
            n_edges,
            expected,
            connectivity: (n_edges as f64 / expected).min(1.0),
            in_tree: true,
        };
        let expected = [
            pair(0, 1, 2, (4.0 * 2.0 + 3.0 * 2.0) / 4.0),
            pair(0, 2, 2, (4.0 * 1.0 + 1.0 * 2.0) / 4.0),
        ];
        assert_eq!(found, expected);
        assert_eq!(found[1].connectivity, 1.0);
    }

    #[test]
    fn the_tree_leaves_out_the_weakest_pair_of_a_circle() {
        let pair = |first, second, connectivity| Connection {
            first,
            second,
            n_edges: 1,
            expected: 1.0,
            connectivity,
            in_tree: false,
        };
        // A circle of 0, 1, 2 with 3 and 4 apart from it.
        let mut found = [
            pair(0, 1, 0.2),
            pair(0, 2, 1.0),
            pair(1, 2, 0.5),
            pair(3, 4, 0.01),
        ];
        mark_tree(&mut found, 5);
        assert_eq!(found.map(|pair| pair.in_tree), [false, true, true, true]);
        // Equal pairs: the first ones.
        let mut equal = [pair(0, 1, 1.0), pair(0, 2, 1.0), pair(1, 2, 1.0)];
        mark_tree(&mut equal, 3);
        assert_eq!(equal.map(|pair| pair.in_tree), [true, true, false]);
    }

    #[test]
    fn numbers_sort_by_value_and_nan_is_no_label() {
        let labels = Series::new("by".into(), [10.0, 2.0, f64::NAN, 2.0]).into_column();
        let (names, found) = groups(&labels, 4).unwrap();
        assert_eq!(names, ["2.0", "10.0"]);
        assert_eq!(found, [1, 0, NO_GROUP, 0]);
        let none = Series::new("by".into(), [f64::NAN; 3]).into_column();
        assert_eq!(groups(&none, 3).unwrap_err().code(), "CP-E215");
        assert_eq!(groups(&none, 4).unwrap_err().code(), "CP-E113");
    }

    #[test]
    fn one_group_or_no_edges_give_no_rows() {
        let one = Series::new("by".into(), ["x", "x"]).into_column();
        let two = Series::new("by".into(), ["x", "y"]).into_column();
        for (indptr, indices, labels) in [
            (vec![0, 1, 2], vec![1, 0], one),
            (vec![0, 0, 0], vec![], two),
        ] {
            let found = paga(&indptr, &indices, &labels).unwrap();
            assert_eq!(found.height(), 0);
            assert_eq!(found.get_column_names(), PAGA_COLUMNS);
        }
    }
}
