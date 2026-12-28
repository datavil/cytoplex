//! `cytoplex.over_representation` and `cytoplex.gsea` (issue #92): gene set enrichment of the
//! tables the differential expression methods return.
//!
//! Does: check the arguments, copy the columns read out of the `polars.DataFrame`s once, run
//! `cytoplex_algo` with the GIL released and put the column of the groups before its result.
//! Does not: run a plan (a lazy table is collected first), or compute anything itself.

use cytoplex_algo::{
    Enriched, GSEA_COLUMNS, GeneSetSizes, Gsea, OVER_REPRESENTATION_COLUMNS, TestedGenes,
};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::atlas::wrong_type;
use crate::chain;
use crate::errors::to_py_err;
use crate::gene_network;
use crate::join_frame::{dtype_name, text};
use crate::terminal::{self, invalid};

/// The column of the groups taken when `groupby` is not given.
const GROUP: &str = "group";
/// The column `selected` is computed into, beside those of the table.
const SELECTED: &str = "__cytoplex_selected";

const NETWORK: &str = "a frame with the text columns 'source' (the set) and 'target' (the gene), \
                       without nulls";

/// A result table given by the user.
struct Table<'py> {
    /// The table, each `NaN` a null.
    frame: Bound<'py, PyAny>,
    columns: Vec<String>,
    genes: TestedGenes,
    /// The column of the groups and the first row of each, if the table has groups.
    groups: Option<(Bound<'py, PyAny>, Vec<usize>)>,
}

impl<'py> Table<'py> {
    /// `CP-E205` for anything but a `polars.DataFrame`; `CP-E215` for a missing column, genes
    /// that are not text, a null gene or group, or a group column named as one of `results`.
    fn read(
        function: &str,
        table: &Bound<'py, PyAny>,
        feature: &str,
        groupby: Option<&str>,
        results: &[&str],
    ) -> PyResult<Self> {
        let py = table.py();
        let polars = py.import("polars")?;
        if !table.is_instance(&polars.getattr("DataFrame")?)? {
            let accepted = "a polars.DataFrame (the collect() of a LazyFrame)";
            return Err(to_py_err(py, &wrong_type(function, accepted, table)));
        }
        let columns: Vec<String> = table.getattr("columns")?.extract()?;
        let refuse = |parameter: &str, value: &str, problem: &str, accepted: &str| {
            let value = format!("'{value}'");
            to_py_err(py, &invalid(function, parameter, value, problem, accepted))
        };
        let names = gene_network::text_column(
            py,
            function,
            "feature",
            table,
            feature,
            "the table's text column that names each row's gene as the network's targets do, \
             without nulls (such as pl.coalesce('symbol', 'feature_id'))",
        )?;
        let has = |name: &str| columns.iter().any(|column| column == name);
        let groupby = groupby.or_else(|| has(GROUP).then_some(GROUP));
        let mut genes = TestedGenes {
            groups: vec![0; names.len()],
            names,
            labels: vec!["the table".to_owned()],
        };
        let groups = match groupby {
            None => None,
            Some(name) => {
                let accepted = "the table's column of comparisons, without nulls (None for a \
                                table of one comparison)";
                if !has(name) {
                    let problem = "the table has no such column";
                    return Err(refuse("groupby", name, problem, accepted));
                }
                if results.contains(&name) {
                    return Err(refuse(
                        "groupby",
                        name,
                        "the result has a column of that name",
                        "a column of another name (rename it first)",
                    ));
                }
                let column = table.call_method1("get_column", (name,))?;
                let labels = text(py, &column)
                    .map_err(|_| refuse("groupby", name, "its values are no labels", accepted))?
                    .into_iter()
                    .collect::<Option<Vec<String>>>()
                    .ok_or_else(|| refuse("groupby", name, "it holds a null", accepted))?;
                let mut numbers = std::collections::HashMap::new();
                let mut first_rows = Vec::new();
                genes.labels.clear();
                for (row, label) in labels.into_iter().enumerate() {
                    genes.groups[row] = *numbers.entry(label.clone()).or_insert_with(|| {
                        first_rows.push(row);
                        genes.labels.push(label);
                        first_rows.len() - 1
                    });
                }
                Some((column, first_rows))
            }
        };
        let floats = polars.getattr("selectors")?.call_method0("float")?;
        let frame = table.call_method1(
            "with_columns",
            (floats.call_method1("fill_nan", (py.None(),))?,),
        )?;
        Ok(Self {
            frame,
            columns,
            genes,
            groups,
        })
    }

    /// Whether `expression` selects each row; `None` where a column it reads is null.
    fn selected(
        &self,
        function: &str,
        expression: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Option<bool>>> {
        let py = expression.py();
        let polars = py.import("polars")?;
        let accepted = "a Polars expression that is true for the genes selected, such as \
                        pl.col('adjusted_p_value') < 0.05";
        if !expression.is_instance(&polars.getattr("Expr")?)? {
            return Err(to_py_err(py, &wrong_type(function, accepted, expression)));
        }
        let refuse = |problem: &str| -> PyResult<PyErr> {
            let error = chain::refuse(function, "selected", expression, problem, accepted)?;
            Ok(to_py_err(py, &error))
        };
        let evaluated = expression
            .call_method1("alias", (SELECTED,))
            .and_then(|selected| self.frame.call_method1("with_columns", (selected,)))
            .and_then(|frame| frame.call_method1("get_column", (SELECTED,)));
        let series = match evaluated {
            Ok(series) => series,
            Err(error)
                if error
                    .is_instance(py, &polars.getattr("exceptions")?.getattr("PolarsError")?) =>
            {
                let text = error.value(py).to_string();
                let first = text.lines().next().unwrap_or_default();
                return Err(refuse(&format!("Polars cannot compute it: {first}"))?);
            }
            Err(error) => return Err(error),
        };
        let dtype = dtype_name(&series)?;
        if dtype != "Boolean" {
            return Err(refuse(&format!("it gives {dtype}, not true or false"))?);
        }
        let mut selected: Vec<Option<bool>> = series.call_method0("to_list")?.extract()?;
        // Polars says that a missing p-value and a small fold change are "false", but a
        // missing p-value and a large one unknown: the background must not depend on that.
        let read: Vec<String> = expression
            .getattr("meta")?
            .call_method0("root_names")?
            .extract()?;
        // The columns of a selector (`cs.` in the text of an expression) or a pattern are not
        // among them, so which genes were tested would not be known.
        if read.is_empty()
            || read.iter().any(|name| !self.columns.contains(name))
            || expression.str()?.to_cow()?.contains("cs.")
        {
            return Err(refuse(
                "it does not name each column it reads, so which genes were tested is not known",
            )?);
        }
        for name in &read {
            let missing = self
                .frame
                .call_method1("get_column", (name,))?
                .call_method0("is_null")?
                .call_method0("to_list")?
                .extract::<Vec<bool>>()?;
            for (answer, missing) in selected.iter_mut().zip(missing) {
                if missing {
                    *answer = None;
                }
            }
        }
        Ok(selected)
    }

    /// The numbers of the column `name`, a missing one `None`.
    fn numbers(&self, function: &str, name: &str) -> PyResult<Vec<Option<f64>>> {
        let py = self.frame.py();
        let refuse = |problem: &str| {
            let accepted = "the table's column of numbers that ranks its genes";
            let value = format!("'{name}'");
            to_py_err(
                py,
                &invalid(function, "statistic", value, problem, accepted),
            )
        };
        if !self.columns.iter().any(|column| column == name) {
            return Err(refuse("the table has no such column"));
        }
        let series = self.frame.call_method1("get_column", (name,))?;
        let dtype = series.getattr("dtype")?;
        if !dtype.call_method0("is_numeric")?.extract::<bool>()? {
            return Err(refuse("it does not hold numbers"));
        }
        series
            .call_method1("cast", (py.import("polars")?.getattr("Float64")?,))?
            .call_method0("to_list")?
            .extract()
    }

    /// The result as a `polars.DataFrame`, with the table's own values of the groups first.
    fn result(&self, enriched: Enriched) -> PyResult<Bound<'py, PyAny>> {
        let py = self.frame.py();
        let frame = crate::handoff::to_polars(py, enriched.frame)?;
        let Some((column, first_rows)) = &self.groups else {
            return Ok(frame);
        };
        let rows: Vec<usize> = (enriched.groups.iter())
            .map(|&group| first_rows[group])
            .collect();
        let labels = column.call_method1("gather", (rows,))?;
        frame.call_method1("insert_column", (0, labels))
    }
}

/// `min_targets` and `max_targets`.
fn sizes(
    py: Python<'_>,
    function: &str,
    min_targets: Option<&Bound<'_, PyAny>>,
    max_targets: Option<&Bound<'_, PyAny>>,
) -> PyResult<GeneSetSizes> {
    let min_targets =
        chain::optional_integer(py, function, "min_targets", min_targets, 1)?.unwrap_or(5);
    Ok(GeneSetSizes {
        min_targets,
        max_targets: chain::optional_integer(
            py,
            function,
            "max_targets",
            max_targets,
            min_targets,
        )?,
    })
}

/// The network's rows. Each is one of a set and a gene.
fn network_rows(
    py: Python<'_>,
    function: &str,
    network: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, String)>> {
    let (sources, targets) = gene_network::labels(py, function, network, NETWORK)?;
    Ok(sources.into_iter().zip(targets).collect())
}

/// Test which gene sets a list of genes has more of than chance gives: over-representation,
/// by the one-sided Fisher's exact test.
///
/// Takes the table of ``Atlas.rank_genes_groups`` or ``Atlas.differential_expression``, once
/// collected, and tests every set of a network in every group of the table. It reads no matrix.
///
/// The result depends on the background: the genes that could have been selected, as they were
/// tested. Taking the whole genome instead makes every set of genes that the tissue expresses
/// look enriched. So the background is the genes of the table, and a table that holds only the
/// selected genes needs ``background``.
///
/// Parameters
/// ----------
/// table : polars.DataFrame
///     One row per gene, or per group and gene. Pass every gene tested, not only the first few
///     of each group (``n_features``).
/// network : polars.DataFrame
///     One row per set and gene: the text columns ``source`` (the set) and ``target`` (the
///     gene), as ``Atlas.score_gene_sets`` takes it. Other columns are ignored, ``weight``
///     too: a network of signed weights is tested without the signs.
/// selected : polars.Expr or None, default=None
///     Which genes of the table are the list, such as
///     ``(pl.col("adjusted_p_value") < 0.05) & (pl.col("log_fold_change") > 1)``. Name its
///     columns with ``pl.col``, not by a selector or a pattern: a gene with a null or ``NaN``
///     in one of them was not tested and is left out of the background. Fill the nulls of the
///     table first to keep it. ``None`` selects every row, and then
///     ``background`` is needed.
/// background : list of str or None, default=None
///     The genes that were tested, in every group, named as in the table; a repeated one counts
///     once. ``None`` for those of each group's own rows.
/// groupby : str or None, default=None
///     The column of the groups, each tested on its own. ``None`` for the column ``group`` if
///     the table has it, else the table is one group.
/// feature : str, default="feature_id"
///     The column that names the genes as ``target`` does. For symbols, join them to the table.
/// min_targets : int, default=5
///     The fewest genes of a set (decoupler's ``tmin``), counted among the background. A set
///     with fewer is not tested and has no row.
/// max_targets : int or None, default=None
///     The most genes of a set, counted likewise; ``None`` for any number.
///
/// Returns
/// -------
/// polars.DataFrame
///     A new frame the caller owns, one row per group and set tested (sets without a selected
///     gene too): the column of the groups, if there is one, then ``source``;
///     ``log_odds_ratio``, the natural logarithm of the odds ratio with 0.5 added to each count,
///     above 0 for an enriched set; ``p_value``; ``adjusted_p_value``, corrected by
///     Benjamini-Hochberg over the sets of the group; the counts ``n_overlap`` (selected genes
///     in the set), ``n_targets`` (background genes in the set), ``n_selected`` and
///     ``n_background`` (``UInt64``); and ``overlap``, the names of the selected genes in the
///     set, in the table's order. Groups come in the table's order, each group's sets by
///     ``p_value``.
///
/// Raises
/// ------
/// ExpressionError
///     ``CP-E205``: ``table`` or ``network`` is not a ``polars.DataFrame``, or ``selected`` no
///     expression.
/// PlanError
///     ``CP-E215``: a column is missing, holds a null or has the wrong dtype; ``network`` has a
///     pair twice; a gene of ``network`` is in several rows of a group; every gene of a group
///     is selected without a ``background``, or one is not in it; no set has enough genes; or
///     a number is out of range.
///
/// Examples
/// --------
/// >>> import polars as pl
/// >>> markers = pl.DataFrame({
/// ...     "group": ["T"] * 6 + ["B"] * 6,
/// ...     "feature_id": ["CD3D", "CD3E", "IL7R", "MS4A1", "CD79A", "ACTB"] * 2,
/// ...     "adjusted_p_value": [0.01, 0.01, 0.02, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 1.0],
/// ... })
/// >>> network = pl.DataFrame({
/// ...     "source": ["T cell", "T cell", "B cell", "B cell"],
/// ...     "target": ["CD3D", "CD3E", "MS4A1", "CD79A"],
/// ... })
/// >>> selected = pl.col("adjusted_p_value") < 0.05
/// >>> result = over_representation(markers, network, selected=selected, min_targets=2)
/// >>> result.select("group", "source", "n_overlap", pl.col("p_value").round(3)).rows()
/// [('T', 'T cell', 2, 0.2), ('T', 'B cell', 0, 1.0), ('B', 'B cell', 2, 0.067), ('B', 'T cell', 0, 1.0)]
/// >>> result["overlap"][0].to_list()
/// ['CD3D', 'CD3E']
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (table, network, /, *, selected = None, background = None, groupby = None, feature = "feature_id", min_targets = None, max_targets = None))]
#[allow(clippy::too_many_arguments)]
#[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
pub fn over_representation<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))] table: &Bound<
        'py,
        PyAny,
    >,
    #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    network: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr = "polars.Expr | None", imports = ("polars",)))]
    selected: Option<&Bound<'py, PyAny>>,
    #[gen_stub(override_type(type_repr = "collections.abc.Iterable[builtins.str] | None", imports = ("collections.abc",)))]
    background: Option<&Bound<'_, PyAny>>,
    groupby: Option<&str>,
    feature: &str,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] min_targets: Option<
        &Bound<'_, PyAny>,
    >,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] max_targets: Option<
        &Bound<'_, PyAny>,
    >,
) -> PyResult<Bound<'py, PyAny>> {
    const FUNCTION: &str = "over_representation";
    let sizes = sizes(py, FUNCTION, min_targets, max_targets)?;
    let background = background
        .map(|names| chain::strings(py, FUNCTION, "background", names))
        .transpose()?;
    let table = Table::read(
        FUNCTION,
        table,
        feature,
        groupby,
        &OVER_REPRESENTATION_COLUMNS,
    )?;
    let network = network_rows(py, FUNCTION, network)?;
    let selected = match selected {
        Some(expression) => table.selected(FUNCTION, expression)?,
        None => vec![Some(true); table.genes.names.len()],
    };
    let genes = &table.genes;
    let enriched = py
        .detach(|| {
            cytoplex_algo::over_representation(
                genes,
                &selected,
                background.as_deref(),
                &network,
                sizes,
            )
        })
        .map_err(|error| to_py_err(py, &error))?;
    table.result(enriched)
}

/// Test which gene sets gather at an end of a ranking of genes: gene set enrichment analysis
/// (GSEA).
///
/// Takes the table of ``Atlas.rank_genes_groups`` or ``Atlas.differential_expression``, once
/// collected, and tests every set of a network in every group of the table. It needs no
/// threshold, as ``over_representation`` does, and reads no matrix.
///
/// The genes are ranked by a statistic, highest first. A sum walks down the ranking: it rises
/// at a gene of the set, by the gene's share of the set's absolute statistics, and falls at any
/// other. The enrichment score is its furthest point from 0. Random sets of as many genes say
/// how far chance gets.
///
/// Parameters
/// ----------
/// table : polars.DataFrame
///     One row per gene, or per group and gene. Pass every gene tested: the first few of each
///     group (``n_features``) are no ranking.
/// network : polars.DataFrame
///     One row per set and gene: the text columns ``source`` (the set) and ``target`` (the
///     gene), as ``Atlas.score_gene_sets`` takes it. Other columns are ignored, ``weight``
///     too: split a network of signed weights into two sets, up and down.
/// statistic : str, default="statistic"
///     The column that ranks the genes, high for those up in the group. A gene with a null or
///     ``NaN`` was not tested and is left out. Genes of equal value have no order, and the walk
///     is read only before and after them.
/// n_permutations : int, default=1000
///     The random sets each set is compared with. No p-value is below about
///     ``2 / n_permutations``: take more to tell the best of many sets apart (at most
///     10,000,000).
/// seed : int, default=0
///     Seed of the random sets (R7, R11).
/// groupby : str or None, default=None
///     The column of the groups, each tested on its own. ``None`` for the column ``group`` if
///     the table has it, else the table is one group.
/// feature : str, default="feature_id"
///     The column that names the genes as ``target`` does. For symbols, join them to the table.
/// min_targets : int, default=5
///     The fewest genes of a set (decoupler's ``tmin``), counted among those tested. A set with
///     fewer is not tested and has no row.
/// max_targets : int or None, default=None
///     The most genes of a set, counted likewise; ``None`` for any number. A set of every gene
///     is never tested.
/// threads : int or None, default=None
///     Threads that score the random sets; ``None`` for one per CPU core. The result does not
///     depend on it (R11).
///
/// Returns
/// -------
/// polars.DataFrame
///     A new frame the caller owns, one row per group and set tested: the column of the groups,
///     if there is one, then ``source``; ``enrichment_score``, from -1 to 1, above 0 for a set
///     at the top of the ranking; ``normalized_score``, the score divided by the mean size of
///     the random scores of its sign, to compare sets of different sizes (null if there is no
///     such random score); ``p_value``, the share of the random scores of its sign at least as
///     far from 0, the set's own counted as one; ``adjusted_p_value``, corrected by
///     Benjamini-Hochberg over the sets of the group; ``n_targets``, the tested genes in the
///     set; and ``leading_edge``, the names of those that make the score, from the end of the
///     ranking inwards, with their number ``n_leading_edge``. Groups come in the table's
///     order, each group's sets by ``p_value``, then by the size of ``normalized_score``.
///
/// Raises
/// ------
/// ExpressionError
///     ``CP-E205``: ``table`` or ``network`` is not a ``polars.DataFrame``.
/// PlanError
///     ``CP-E215``: a column is missing, holds a null or has the wrong dtype; a statistic is
///     infinite; ``network`` has a pair twice; a gene of ``network`` is in several rows of a
///     group; no set has enough genes; or a number is out of range.
///
/// Examples
/// --------
/// >>> import polars as pl
/// >>> ranked = pl.DataFrame({
/// ...     "feature_id": ["CD3D", "CD3E", "IL7R", "ACTB", "CD79A", "MS4A1"],
/// ...     "statistic": [9.0, 7.0, 4.0, 0.5, -6.0, -8.0],
/// ... })
/// >>> network = pl.DataFrame({
/// ...     "source": ["T cell", "T cell", "T cell", "B cell", "B cell"],
/// ...     "target": ["CD3D", "CD3E", "ACTB", "MS4A1", "CD79A"],
/// ... })
/// >>> result = gsea(ranked, network, min_targets=2).sort("source")
/// >>> result.select("source", pl.col("enrichment_score").round(2), "leading_edge").rows()
/// [('B cell', -1.0, ['MS4A1', 'CD79A']), ('T cell', 0.97, ['CD3D', 'CD3E'])]
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (table, network, /, *, statistic = "statistic", n_permutations = None, seed = None, groupby = None, feature = "feature_id", min_targets = None, max_targets = None, threads = None))]
#[allow(clippy::too_many_arguments)]
#[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
pub fn gsea<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))] table: &Bound<
        'py,
        PyAny,
    >,
    #[gen_stub(override_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    network: &Bound<'_, PyAny>,
    statistic: &str,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
    n_permutations: Option<&Bound<'_, PyAny>>,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] seed: Option<
        &Bound<'_, PyAny>,
    >,
    groupby: Option<&str>,
    feature: &str,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] min_targets: Option<
        &Bound<'_, PyAny>,
    >,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] max_targets: Option<
        &Bound<'_, PyAny>,
    >,
    #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] threads: Option<
        &Bound<'_, PyAny>,
    >,
) -> PyResult<Bound<'py, PyAny>> {
    const FUNCTION: &str = "gsea";
    let parameters = Gsea {
        n_permutations: chain::optional_integer(py, FUNCTION, "n_permutations", n_permutations, 1)?
            .unwrap_or(1000),
        seed: chain::optional_integer(py, FUNCTION, "seed", seed, 0)?.unwrap_or(0),
        sizes: sizes(py, FUNCTION, min_targets, max_targets)?,
    };
    let threads = terminal::threads(py, FUNCTION, threads)?;
    let table = Table::read(FUNCTION, table, feature, groupby, &GSEA_COLUMNS)?;
    let network = network_rows(py, FUNCTION, network)?;
    let statistics = table.numbers(FUNCTION, statistic)?;
    let genes = &table.genes;
    let enriched = py
        .detach(|| cytoplex_algo::gsea(genes, &statistics, &network, &parameters, threads))
        .map_err(|error| to_py_err(py, &error))?;
    table.result(enriched)
}
