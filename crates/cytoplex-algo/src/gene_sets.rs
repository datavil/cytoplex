//! The genes of a result table matched with the gene sets of a network (issue #92), for
//! `over_representation.rs` and `gsea.rs`.
//!
//! Does: hold a table's genes split into groups (one comparison each) and a network's sets;
//! find each set's targets among the genes tested in a group; leave out the sets with too
//! few or too many of them; refuse a target that stands for several rows of a group.
//! Does not: test anything, or read Python objects (`cytoplex-py`'s `enrichment.rs`).

use std::collections::{BTreeMap, HashMap, HashSet};

use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, PlSmallStr, PolarsError};

/// How many names an error lists.
const SHOWN_NAMES: usize = 5;

/// The genes of a result table, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct TestedGenes {
    /// The name of each row's gene, as the network's targets name it.
    pub names: Vec<String>,
    /// The group of each row, an index into `labels`.
    pub groups: Vec<usize>,
    /// The groups' names, for messages.
    pub labels: Vec<String>,
}

impl TestedGenes {
    /// The rows of each group, in the table's order.
    pub(crate) fn rows_by_group(&self) -> Vec<Vec<usize>> {
        let mut rows = vec![Vec::new(); self.labels.len()];
        for (row, &group) in self.groups.iter().enumerate() {
            rows[group].push(row);
        }
        rows
    }

    /// `group` in a message.
    pub(crate) fn place(&self, group: usize) -> String {
        match self.labels.as_slice() {
            [_] => "the table".to_owned(),
            labels => format!("group {}", shown(&[&labels[group]])),
        }
    }
}

/// The least and the most tested targets of a set that is tested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneSetSizes {
    /// The least (decoupler's `tmin`).
    pub min_targets: u64,
    /// The most; `None` for any number.
    pub max_targets: Option<u64>,
}

impl GeneSetSizes {
    pub(crate) fn accepts(self, n_targets: usize) -> bool {
        let n_targets = n_targets as u64;
        n_targets >= self.min_targets && self.max_targets.is_none_or(|most| n_targets <= most)
    }
}

/// A network's rows: the set (`source`) and the gene (`target`) of each.
pub type GeneSetRows = [(String, String)];

/// A result: one row per group and set.
#[derive(Debug, Clone)]
pub struct Enriched {
    /// The rows, without their group.
    pub frame: DataFrame,
    /// The group of each row, an index into [`TestedGenes::labels`].
    pub groups: Vec<usize>,
}

/// The sets of a network, by name, over its distinct targets.
pub(crate) struct GeneSets<'a> {
    function: &'static str,
    /// Each set's name and the numbers of its targets.
    pub(crate) sets: Vec<(&'a str, Vec<usize>)>,
    numbers: HashMap<&'a str, usize>,
}

/// `CP-E215` for argument `parameter` of `function`.
pub(crate) fn refuse(
    function: &str,
    parameter: &str,
    value: impl Into<String>,
    problem: impl Into<String>,
    accepted: &str,
) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: function.to_owned(),
        parameter: parameter.to_owned(),
        value: value.into(),
        problem: problem.into(),
        accepted: accepted.to_owned(),
    }
}

/// `'a', 'b', ... 3 more`.
pub(crate) fn shown(names: &[&str]) -> String {
    let mut text = names
        .iter()
        .take(SHOWN_NAMES)
        .map(|name| format!("'{name}'"))
        .collect::<Vec<_>>()
        .join(", ");
    if names.len() > SHOWN_NAMES {
        text.push_str(&format!(", ... {} more", names.len() - SHOWN_NAMES));
    }
    text
}

impl<'a> GeneSets<'a> {
    /// The sets of `rows`, for `function`.
    ///
    /// # Errors
    /// `CP-E215` for a set that has a target twice.
    pub(crate) fn new(
        function: &'static str,
        rows: &'a GeneSetRows,
    ) -> Result<Self, CytoplexError> {
        let mut numbers = HashMap::new();
        let mut sets: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        let mut pairs = HashSet::with_capacity(rows.len());
        for (source, target) in rows {
            let next = numbers.len();
            let number = *numbers.entry(target.as_str()).or_insert(next);
            if !pairs.insert((source.as_str(), number)) {
                return Err(refuse(
                    function,
                    "network",
                    format!("{} -> {}", shown(&[source]), shown(&[target])),
                    "the set has this target more than once",
                    "each pair of source and target once (such as \
                     network.unique(['source', 'target']))",
                ));
            }
            sets.entry(source).or_default().push(number);
        }
        Ok(Self {
            function,
            sets: sets.into_iter().collect(),
            numbers,
        })
    }

    /// The number of the target `name`, if a set has it.
    pub(crate) fn number(&self, name: &str) -> Option<usize> {
        self.numbers.get(name).copied()
    }

    /// The distinct targets.
    pub(crate) fn n_targets(&self) -> usize {
        self.numbers.len()
    }

    /// For each target, its place among `rows`, which are of one group.
    ///
    /// # Errors
    /// `CP-E215` for a target that several of `rows` name: it is not known which is meant.
    pub(crate) fn places(
        &self,
        genes: &TestedGenes,
        rows: &[usize],
    ) -> Result<Vec<Option<usize>>, CytoplexError> {
        let mut places = vec![None; self.n_targets()];
        let mut repeated = Vec::new();
        for (place, &row) in rows.iter().enumerate() {
            let name = genes.names[row].as_str();
            if let Some(number) = self.number(name)
                && places[number].replace(place).is_some()
                && !repeated.contains(&name)
            {
                repeated.push(name);
            }
        }
        if repeated.is_empty() {
            return Ok(places);
        }
        let place = genes.place(rows.first().map_or(0, |&row| genes.groups[row]));
        Err(refuse(
            self.function,
            "table",
            shown(&repeated),
            format!(
                "{place} has {} targets of the network in several rows",
                repeated.len()
            ),
            "one row per gene and group: name the column of the comparisons with groupby=, or \
             keep one row of a gene",
        ))
    }

    /// `CP-E215` when no set was tested in any group.
    pub(crate) fn none_tested(&self, sizes: GeneSetSizes) -> CytoplexError {
        let range = match sizes.max_targets {
            Some(most) => format!("from {} to {most}", sizes.min_targets),
            None => format!("{} or more", sizes.min_targets),
        };
        refuse(
            self.function,
            "network",
            format!("{} sets", self.sets.len()),
            format!("no set has {range} targets (min_targets, max_targets) among the tested genes"),
            "a network whose targets are named as the table's genes are (feature= takes another \
             column of the table, such as one of symbols)",
        )
    }
}

/// The result frame. Its columns have one length and different names, so this never fails; an
/// error is still a coded one.
pub(crate) fn built(
    frame: Result<DataFrame, PolarsError>,
    function: &str,
) -> Result<DataFrame, CytoplexError> {
    frame.map_err(|error| {
        refuse(
            function,
            "table",
            "the result",
            error.to_string(),
            "a table",
        )
    })
}

/// The column names of a result as Polars takes them.
pub(crate) fn column_names<const N: usize>(names: [&'static str; N]) -> [PlSmallStr; N] {
    names.map(PlSmallStr::from_static)
}
