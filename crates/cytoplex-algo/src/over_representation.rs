//! Over-representation of gene sets in a list of genes (issue #92): the one-sided Fisher's
//! exact test, as SciPy's `fisher_exact(table, alternative="greater")`.
//!
//! Does: for each group of a result table and each set, count the selected genes in the set
//! against the background, the genes that were tested: those of the group's rows, or a list
//! given. The result has the log odds ratio with 0.5 added to each count (decoupler's
//! `mt.ora`), the p-value, its Benjamini-Hochberg correction over the group's sets, the counts
//! and the genes found.
//! Does not: choose the genes, or take the genome for the background.

use std::collections::HashSet;

use cytoplex_error::CytoplexError;
use cytoplex_exec::hypergeometric_tail;
use polars::chunked_array::builder::{ListBuilderTrait, ListStringChunkedBuilder};
use polars::prelude::{DataFrame, IntoColumn, IntoSeries, NamedFrom, Series};

use crate::distributions::benjamini_hochberg;
use crate::gene_sets::{
    Enriched, GeneSetRows, GeneSetSizes, GeneSets, TestedGenes, built, column_names, refuse, shown,
};

const FUNCTION: &str = "over_representation";

/// The columns of [`over_representation()`]'s frame, in order.
pub const OVER_REPRESENTATION_COLUMNS: [&str; 9] = [
    "source",
    "log_odds_ratio",
    "p_value",
    "adjusted_p_value",
    "n_overlap",
    "n_targets",
    "n_selected",
    "n_background",
    "overlap",
];

/// One set in one group.
struct Tested<'a> {
    group: usize,
    source: &'a str,
    log_odds_ratio: f64,
    p_value: f64,
    adjusted: f64,
    n_targets: u64,
    n_selected: u64,
    n_background: u64,
    overlap: Vec<&'a str>,
}

/// Test each set of `network` for more of the selected genes than chance gives.
///
/// `selected` says of each row of `genes` whether it is selected; `None` for a gene that was
/// not tested. `background` holds the genes tested (each counts once); without it they are the
/// rows of a group that are not `None`. Rows come by group, then p-value (ties: the higher
/// odds, then the name).
///
/// # Errors
/// `CP-E215` for a target in several rows of a group, a set with a target twice, a selected
/// gene that is not in `background`, a group whose genes are all selected without a
/// `background`, or no set of the accepted size in any group.
pub fn over_representation(
    genes: &TestedGenes,
    selected: &[Option<bool>],
    background: Option<&[String]>,
    network: &GeneSetRows,
    sizes: GeneSetSizes,
) -> Result<Enriched, CytoplexError> {
    let sets = GeneSets::new(FUNCTION, network)?;
    let given: Option<HashSet<&str>> =
        background.map(|names| names.iter().map(String::as_str).collect());
    let mut tested: Vec<Tested<'_>> = Vec::new();
    for (group, mut rows) in genes.rows_by_group().into_iter().enumerate() {
        rows.retain(|&row| match given {
            Some(_) => selected[row] == Some(true),
            None => selected[row].is_some(),
        });
        let places = sets.places(genes, &rows)?;
        let is_chosen = |row: usize| selected[row] == Some(true);
        let names = |rows: &mut dyn Iterator<Item = usize>| -> HashSet<&str> {
            rows.map(|row| genes.names[row].as_str()).collect()
        };
        let chosen = names(&mut rows.iter().copied().filter(|&row| is_chosen(row)));
        let n_background = if let Some(given) = &given {
            let mut absent: Vec<&str> = chosen.difference(given).copied().collect();
            if !absent.is_empty() {
                absent.sort_unstable();
                return Err(refuse(
                    FUNCTION,
                    "background",
                    shown(&absent),
                    format!("{} selected genes are not in it", absent.len()),
                    "every gene that was tested, named as in the table, the selected ones too,",
                ));
            }
            given.len()
        } else {
            let all = names(&mut rows.iter().copied()).len();
            if all > 0 && chosen.len() == all {
                return Err(refuse(
                    FUNCTION,
                    "background",
                    "None",
                    format!(
                        "every gene of {} is selected, so the table does not say which genes were \
                         tested",
                        genes.place(group)
                    ),
                    "the genes that were tested (such as the IDs of the atlas's features), or \
                     pass the whole table and the choice as selected=, not None",
                ));
            }
            all
        };
        let in_background: Vec<bool> = match &given {
            None => places.iter().map(Option::is_some).collect(),
            Some(given) => {
                let mut found = vec![false; sets.n_targets()];
                for name in given {
                    if let Some(number) = sets.number(name) {
                        found[number] = true;
                    }
                }
                found
            }
        };
        let first = tested.len();
        for (source, targets) in &sets.sets {
            let n_targets = targets
                .iter()
                .filter(|&&target| in_background[target])
                .count();
            if !sizes.accepts(n_targets) || n_targets == 0 {
                continue;
            }
            let mut found: Vec<usize> = (targets.iter())
                .filter_map(|&target| places[target])
                .filter(|&place| is_chosen(rows[place]))
                .collect();
            found.sort_unstable();
            let count = |n: usize| n as f64 + 0.5;
            let (hits, drawn) = (found.len(), chosen.len());
            let outside = n_background - n_targets - (drawn - hits);
            tested.push(Tested {
                group,
                source,
                log_odds_ratio: ((count(hits) * count(outside))
                    / (count(n_targets - hits) * count(drawn - hits)))
                .ln(),
                p_value: hypergeometric_tail(
                    hits as u64,
                    n_targets as u64,
                    n_background as u64,
                    drawn as u64,
                ),
                adjusted: 0.0,
                n_targets: n_targets as u64,
                n_selected: drawn as u64,
                n_background: n_background as u64,
                overlap: (found.iter())
                    .map(|&place| genes.names[rows[place]].as_str())
                    .collect(),
            });
        }
        let of_group = &mut tested[first..];
        let p_values: Vec<f64> = of_group.iter().map(|set| set.p_value).collect();
        for (set, adjusted) in of_group.iter_mut().zip(benjamini_hochberg(&p_values)) {
            set.adjusted = adjusted;
        }
        // Stable: ties keep the order of the names.
        of_group.sort_by(|a, b| {
            (a.p_value.total_cmp(&b.p_value)).then(b.log_odds_ratio.total_cmp(&a.log_odds_ratio))
        });
    }
    if tested.is_empty() {
        return Err(sets.none_tested(sizes));
    }
    Ok(Enriched {
        frame: frame(&tested)?,
        groups: tested.iter().map(|set| set.group).collect(),
    })
}

fn frame(tested: &[Tested<'_>]) -> Result<DataFrame, CytoplexError> {
    let [
        source,
        odds,
        p_value,
        adjusted,
        n_overlap,
        n_targets,
        n_selected,
        n_background,
        overlap,
    ] = column_names(OVER_REPRESENTATION_COLUMNS);
    let float = |value: fn(&Tested<'_>) -> f64| -> Vec<f64> { tested.iter().map(value).collect() };
    let count = |value: fn(&Tested<'_>) -> u64| -> Vec<u64> { tested.iter().map(value).collect() };
    let n_genes = tested.iter().map(|set| set.overlap.len()).sum();
    let mut genes = ListStringChunkedBuilder::new(overlap, tested.len(), n_genes);
    for set in tested {
        genes.append_values_iter(set.overlap.iter().copied());
    }
    let sources: Vec<&str> = tested.iter().map(|set| set.source).collect();
    let frame = DataFrame::new(
        tested.len(),
        vec![
            Series::new(source, sources).into_column(),
            Series::new(odds, float(|set| set.log_odds_ratio)).into_column(),
            Series::new(p_value, float(|set| set.p_value)).into_column(),
            Series::new(adjusted, float(|set| set.adjusted)).into_column(),
            Series::new(n_overlap, count(|set| set.overlap.len() as u64)).into_column(),
            Series::new(n_targets, count(|set| set.n_targets)).into_column(),
            Series::new(n_selected, count(|set| set.n_selected)).into_column(),
            Series::new(n_background, count(|set| set.n_background)).into_column(),
            genes.finish().into_series().into_column(),
        ],
    );
    built(frame, FUNCTION)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn genes(names: &[&str], groups: &[usize]) -> TestedGenes {
        let n_groups = groups.iter().max().map_or(0, |&group| group + 1);
        TestedGenes {
            names: names.iter().map(|&name| name.to_owned()).collect(),
            groups: groups.to_vec(),
            labels: (0..n_groups)
                .map(|group| format!("group {group}"))
                .collect(),
        }
    }

    fn network(rows: &[(&str, &str)]) -> Vec<(String, String)> {
        rows.iter()
            .map(|&(source, target)| (source.to_owned(), target.to_owned()))
            .collect()
    }

    const ANY: GeneSetSizes = GeneSetSizes {
        min_targets: 1,
        max_targets: None,
    };

    fn floats(result: &Enriched, name: &str) -> Vec<f64> {
        let column = result.frame.column(name).unwrap().f64().unwrap();
        column.into_no_null_iter().collect()
    }

    fn counts(result: &Enriched, name: &str) -> Vec<u64> {
        let column = result.frame.column(name).unwrap().u64().unwrap();
        column.into_no_null_iter().collect()
    }

    #[test]
    fn the_background_is_the_rows_with_an_answer() {
        // 10 tested genes and one that was not (k), 4 selected, 3 of them in the set of 4.
        let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"];
        let genes = genes(&names, &[0; 11]);
        let mut selected = [Some(false); 11];
        selected[..4].fill(Some(true));
        selected[10] = None;
        let rows = network(&[("s", "c"), ("s", "a"), ("s", "b"), ("s", "j"), ("s", "k")]);
        let result = over_representation(&genes, &selected, None, &rows, ANY).unwrap();
        // C(4,3) C(6,1) / C(10,4) + 1 / C(10,4) = 25 / 210.
        assert!((floats(&result, "p_value")[0] - 25.0 / 210.0).abs() < 1e-14);
        let odds = (3.5 * 5.5 / (1.5 * 1.5_f64)).ln();
        assert!((floats(&result, "log_odds_ratio")[0] - odds).abs() < 1e-14);
        assert_eq!(counts(&result, "n_targets"), [4]);
        assert_eq!(counts(&result, "n_background"), [10]);
        // A given background counts each gene once, and its genes need no row.
        let background: Vec<String> = (0..20)
            .map(|index| format!("x{index}"))
            .chain(names.iter().map(|&name| name.to_owned()))
            .chain(["a".to_owned()])
            .collect();
        let result = over_representation(&genes, &selected, Some(&background), &rows, ANY).unwrap();
        assert_eq!(counts(&result, "n_background"), [31]);
        assert_eq!(counts(&result, "n_targets"), [5]);
    }

    #[test]
    fn unclear_input_is_refused() {
        let rows = network(&[("s", "a"), ("s", "b")]);
        let table = genes(&["a", "b", "a"], &[0, 0, 0]);
        let refused = |genes: &TestedGenes, selected: &[Option<bool>], background, text: &str| {
            let error = over_representation(genes, selected, background, &rows, ANY)
                .unwrap_err()
                .to_string();
            assert!(error.contains(text), "{error}");
        };
        let mixed = [Some(true), Some(false), Some(false)];
        refused(
            &table,
            &mixed,
            None,
            "1 targets of the network in several rows",
        );
        // The same rows as two comparisons are fine, but for a group with every gene selected.
        let table = genes(&["a", "b", "a"], &[0, 0, 1]);
        assert!(over_representation(&table, &mixed, None, &rows, ANY).is_ok());
        refused(
            &table,
            &[Some(true); 3],
            None,
            "every gene of group 'group 0' is selected",
        );
        let background = ["a".to_owned()];
        refused(
            &table,
            &[Some(true); 3],
            Some(&background),
            "1 selected genes are not in it",
        );
        // A repeated gene that no set has is one gene.
        let table = genes(&["x", "x", "a"], &[0, 0, 0]);
        let result = over_representation(&table, &mixed, None, &rows, ANY).unwrap();
        assert_eq!(counts(&result, "n_background"), [2]);
    }
}
