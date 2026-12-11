//! Outlier flags in the executor (task 6.22): the statistics pass of a cell step holding
//! `is_outlier` leaves, and the flags its blocks compute with what the pass found.
//!
//! Does: stream the steps below the cell step once with a step that computes each
//! outlier leaf's input (as `Float64`) and group column (as text) per block, gather each
//! group's values that are neither null nor `NaN` ([`gather`]), and turn them into
//! limits per group ([`OutlierGroups`], scater's `isOutlier`: median, MAD times the
//! constant, `median -/+ n_mads * mad`). A block then flags each row against its
//! group's limits ([`OutlierGroups::flags`]): null for a null or `NaN` value, a null
//! group, or a group without values. A median does not depend on the order of the
//! values, so the flags are the same on any thread count and block size (R11).
//! Does not: compute the input (the cell step's evaluation does), or check names (the
//! resolver did, R6).

use std::collections::HashMap;

use cytoplex_core::{Outlier, OutlierLimits};
use cytoplex_error::CytoplexError;
use polars::prelude::{BooleanChunked, DataType, IntoSeries, NewChunkedArray, Series};
use zarrs::storage::ReadableStorageTraits;

use crate::block_stream::{StreamSource, Windows};
use crate::cell_block_pool::CellBlockPool;

/// The name of the gathering step's column of outlier leaf `index`: its values
/// (`group: false`) or its group (`group: true`). Starts with a NUL, which no column
/// name a plan writes holds.
pub(crate) fn gathered_column(index: usize, group: bool) -> String {
    let what = if group { "group" } else { "value" };
    format!("\u{0}is_outlier:{index}:{what}")
}

/// The limits of an outlier leaf per group, from its statistics pass.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OutlierGroups {
    /// Without `by`: the limits over every cell.
    all: Option<OutlierLimits>,
    /// With `by`: the limits of each group (by its value as text).
    groups: HashMap<String, OutlierLimits>,
    grouped: bool,
}

/// What the statistics pass gathers for one outlier leaf: each group's values.
#[derive(Debug, Default)]
struct Gathered {
    all: Vec<f64>,
    groups: HashMap<String, Vec<f64>>,
}

/// Runs `source`, whose last step computes the [`gathered_column`]s of `outliers`, and
/// returns each leaf's limits per group.
///
/// # Errors
/// - Those of the stream (reads, the steps' evaluations).
/// - `CP-E113` if a gathered column is missing or not of its dtype (a cytoplex bug).
pub(crate) fn gather<S>(
    source: &StreamSource<S>,
    thread_pool: &rayon::ThreadPool,
    outliers: &[Outlier],
    table: &str,
) -> Result<Vec<OutlierGroups>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
{
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: table.to_owned(),
        problem,
    };
    let pool = CellBlockPool::new(source.window.get());
    let mut gathered: Vec<Gathered> = outliers.iter().map(|_| Gathered::default()).collect();
    thread_pool.install(|| -> Result<(), CytoplexError> {
        let mut windows = Windows::open(source, &pool)?;
        while let Some(items) = windows.next_window() {
            for item in items {
                let block = item?;
                for (index, (outlier, found)) in outliers.iter().zip(&mut gathered).enumerate() {
                    let column = |group: bool| {
                        block
                            .columns
                            .column(&gathered_column(index, group))
                            .map(|column| column.as_materialized_series().clone())
                            .map_err(|error| corrupt(error.to_string()))
                    };
                    let values = values_of(&column(false)?, table)?;
                    if outlier.by.is_some() {
                        let groups = groups_of(&column(true)?, table)?;
                        for (value, group) in values.into_iter().zip(groups) {
                            if let (Some(value), Some(group)) = (value, group) {
                                found.groups.entry(group).or_default().push(value);
                            }
                        }
                    } else {
                        found.all.extend(values.into_iter().flatten());
                    }
                }
                for (_, layer) in block.layers {
                    pool.recycle(layer);
                }
            }
        }
        Ok(())
    })?;
    Ok(outliers
        .iter()
        .zip(gathered)
        .map(|(outlier, mut found)| OutlierGroups {
            all: (outlier.by.is_none()).then(|| OutlierLimits::of(outlier, &mut found.all)),
            groups: found
                .groups
                .into_iter()
                .map(|(group, mut values)| (group, OutlierLimits::of(outlier, &mut values)))
                .collect(),
            grouped: outlier.by.is_some(),
        })
        .collect())
}

impl OutlierGroups {
    /// Each row's flag: `values` (any numeric dtype) against the limits of its group
    /// (`groups`, any dtype; `None` without `by`). Null for a null or `NaN` value, a
    /// null group or a group the pass did not see with a value.
    ///
    /// # Errors
    /// `CP-E113` if `values` is not numeric (a cytoplex bug: the resolver checked it).
    pub(crate) fn flags(
        &self,
        values: &Series,
        groups: Option<&Series>,
        table: &str,
    ) -> Result<Series, CytoplexError> {
        let values = values_of(values, table)?;
        let flags: Vec<Option<bool>> = match (self.grouped, groups) {
            (true, Some(groups)) => values
                .into_iter()
                .zip(groups_of(groups, table)?)
                .map(|(value, group)| {
                    group
                        .and_then(|group| self.groups.get(&group))
                        .and_then(|limits| limits.flag(value))
                })
                .collect(),
            _ => values
                .into_iter()
                .map(|value| self.all.and_then(|limits| limits.flag(value)))
                .collect(),
        };
        Ok(BooleanChunked::from_iter_options("".into(), flags.into_iter()).into_series())
    }
}

/// `values` as `f64` (null kept; `NaN` kept, the limits skip it).
fn values_of(values: &Series, table: &str) -> Result<Vec<Option<f64>>, CytoplexError> {
    let cast = values
        .cast(&DataType::Float64)
        .map_err(|error| CytoplexError::CorruptTable {
            path: table.to_owned(),
            problem: format!("is_outlier's input is not numeric: {error}"),
        })?;
    let values = cast.f64().map_err(|error| CytoplexError::CorruptTable {
        path: table.to_owned(),
        problem: error.to_string(),
    })?;
    Ok(values
        .iter()
        .map(|value| value.filter(|value| !value.is_nan()))
        .collect())
}

/// `groups` as text (labels for an `Enum` or categorical column), null kept.
fn groups_of(groups: &Series, table: &str) -> Result<Vec<Option<String>>, CytoplexError> {
    let cast = groups
        .cast(&DataType::String)
        .map_err(|error| CytoplexError::CorruptTable {
            path: table.to_owned(),
            problem: format!("is_outlier's group column cannot be read as text: {error}"),
        })?;
    let text = cast.str().map_err(|error| CytoplexError::CorruptTable {
        path: table.to_owned(),
        problem: error.to_string(),
    })?;
    Ok(text.iter().map(|group| group.map(str::to_owned)).collect())
}

/// The distinct outlier leaves of `leaves`, in order.
pub(crate) fn distinct(leaves: impl Iterator<Item = Outlier>) -> Vec<Outlier> {
    let mut found: Vec<Outlier> = Vec::new();
    for leaf in leaves {
        if !found.contains(&leaf) {
            found.push(leaf);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use cytoplex_core::{CellExpr, OutlierSide};
    use polars::prelude::NamedFrom;

    use super::*;

    fn outlier(by: Option<&str>) -> Outlier {
        Outlier {
            input: CellExpr::column("x"),
            n_mads: 1.0,
            by: by.map(str::to_owned),
            side: OutlierSide::Both,
            constant: 1.0,
        }
    }

    #[test]
    fn flags_by_group_and_nulls() {
        let mut groups = HashMap::new();
        groups.insert(
            "a".to_owned(),
            OutlierLimits::of(&outlier(Some("g")), &mut [1.0, 2.0, 3.0]),
        );
        let found = OutlierGroups {
            all: None,
            groups,
            grouped: true,
        };
        let values = Series::new(
            "".into(),
            [Some(1.0), Some(5.0), None, Some(f64::NAN), Some(2.0)],
        );
        let group = Series::new(
            "".into(),
            [Some("a"), Some("a"), Some("a"), Some("a"), Some("b")],
        );
        let flags = found.flags(&values, Some(&group), "t").unwrap();
        let flags: Vec<Option<bool>> = flags.bool().unwrap().iter().collect();
        assert_eq!(flags, [Some(false), Some(true), None, None, None]);
    }
}
