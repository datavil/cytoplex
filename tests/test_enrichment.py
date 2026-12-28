"""Gene set enrichment of result tables (issue #92): ``over_representation`` against SciPy's
``fisher_exact`` and decoupler's ``mt.ora``, ``gsea`` against decoupler's ``mt.gsea``.

What it does: compare both with the references on random rankings and sets; check the
permutations against every possible set of a small ranking; run both on the markers of
pbmc3k's clusters, where the cell types are known; and check what cytoplex does about ties,
repeated and untested genes, missing values, groups and wrong input.
"""

# scanpy, pandas, scipy and decoupler ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import math
from itertools import combinations
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from cytoplex import gsea, over_representation
from parity import tolerance
from scipy.stats import fisher_exact

N_GENES = 2000
GENES = [f"gene {number}" for number in range(N_GENES)]
# Well-known markers of the blood cell types in pbmc3k.
IMMUNE_SETS = {
    "T cell": "CD3D CD3E CD3G CD2 CD7 IL7R LCK TRAT1 LEF1 TCF7",
    "B cell": "CD79A CD79B MS4A1 CD19 CD22 TCL1A BANK1 FCRLA VPREB3 BLK",
    "NK cell": "GNLY NKG7 KLRD1 KLRF1 NCAM1 FGFBP2 SPON2 GZMB PRF1 XCL2",
    "Monocyte": "CD14 LYZ S100A8 S100A9 FCN1 CST3 LGALS2 MS4A6A VCAN CSF1R",
    "Platelet": "PF4 PPBP GP9 ITGA2B TUBB1 SDPR GNG11 CLU TREML1 CMTM5",
    "MHC class II": "HLA-DRA HLA-DRB1 HLA-DPA1 HLA-DPB1 HLA-DQA1 HLA-DQB1 CD74 HLA-DMA",
    "Ribosome": "RPL3 RPL5 RPL10 RPL13 RPL32 RPS3 RPS6 RPS12 RPS18 RPS27",
}


def _network(sets: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(
        [(name, str(gene)) for name, genes in sets.items() for gene in genes],
        schema=["source", "target"],
        orient="row",
    )


def _ranked() -> pl.DataFrame:
    """Two groups of the same genes with statistics of their own, all different."""
    rng = np.random.default_rng(0)
    return pl.concat(
        pl.DataFrame(
            {
                "group": group,
                "feature_id": GENES,
                "statistic": rng.normal(shift, 3, N_GENES),
            }
        )
        for group, shift in [("b", 0.0), ("a", 0.5)]
    )


def _sets(ranked: pl.DataFrame) -> pl.DataFrame:
    """Random sets, one at each end of group b's ranking, and genes that were not tested."""
    rng = np.random.default_rng(1)
    sets: dict[str, Any] = {
        f"set {number:02}": rng.choice(GENES, int(rng.integers(5, 300)), replace=False)
        for number in range(30)
    }
    order = ranked.filter(group="b").sort("statistic")["feature_id"]
    sets["down"] = order[:200].gather_every(5)
    sets["up"] = order[-100:].gather_every(4)
    sets["too small"] = [*GENES[:4], "absent 1", "absent 2"]
    return pl.concat([_network(sets), _network({"set 00": ["absent 3"]})])


@pytest.fixture(scope="module")
def ranked() -> pl.DataFrame:
    return _ranked()


@pytest.fixture(scope="module")
def network(ranked: pl.DataFrame) -> pl.DataFrame:
    return _sets(ranked)


def _row(ranked: pl.DataFrame, group: str) -> Any:
    """One group as decoupler takes it: an observation by genes."""
    pd = pytest.importorskip("pandas")
    frame = ranked.filter(group=group)
    return pd.DataFrame(
        [frame["statistic"].to_numpy()],
        index=[group],
        columns=frame["feature_id"].to_list(),
    )


def test_over_representation_equals_scipy(
    ranked: pl.DataFrame, network: pl.DataFrame
) -> None:
    selected = pl.col("statistic").rank(descending=True).over("group") <= 150
    result = over_representation(ranked, network, selected=selected)
    assert result["group"].unique(maintain_order=True).to_list() == ["b", "a"]
    assert result.height == 2 * 32  # "too small" is not tested
    for row in result.iter_rows(named=True):
        hits, targets, drawn = row["n_overlap"], row["n_targets"], row["n_selected"]
        rest = row["n_background"] - targets - drawn + hits
        table = [[hits, targets - hits], [drawn - hits, rest]]
        expected = fisher_exact(table, alternative="greater")[1]
        assert row["p_value"] == pytest.approx(
            expected, rel=tolerance("over_representation.p_value"), abs=0
        )
        assert (drawn, row["n_background"], len(row["overlap"])) == (150, N_GENES, hits)
    # The counts and genes, by hand.
    chosen = set(ranked.filter(selected, group="b")["feature_id"])
    of_set = set(network.filter(source="up")["target"])
    up = result.row(
        by_predicate=(pl.col("group") == "b") & (pl.col("source") == "up"), named=True
    )
    assert set(up["overlap"]) == chosen & of_set
    assert result["source"][0] == "up"


def test_over_representation_equals_decoupler(
    ranked: pl.DataFrame, network: pl.DataFrame
) -> None:
    dc = pytest.importorskip("decoupler")
    top = pl.col("statistic").rank(descending=True).over("group") <= 150
    found = over_representation(ranked, network, selected=top)
    for group in ("a", "b"):
        scores, _ = dc.mt.ora(
            _row(ranked, group), network.to_pandas(), n_up=150, n_bg=None
        )
        frame = found.filter(group=group)
        assert set(frame["source"]) == set(scores.columns)
        np.testing.assert_allclose(
            frame["log_odds_ratio"].to_numpy(),
            scores.loc[group, frame["source"].to_list()].to_numpy(),
            rtol=tolerance("over_representation.log_odds_ratio"),
        )


def test_correction_is_within_each_group(
    ranked: pl.DataFrame, network: pl.DataFrame
) -> None:
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    top = pl.col("statistic") > 4
    for found in (
        over_representation(ranked, network, selected=top),
        gsea(ranked, network, n_permutations=200),
    ):
        for _, frame in found.group_by("group"):
            expected = multitest.multipletests(
                frame["p_value"].to_numpy(), method="fdr_bh"
            )[1]
            np.testing.assert_allclose(
                frame["adjusted_p_value"].to_numpy(), expected, rtol=1e-12
            )


def test_gsea_scores_equal_decoupler(
    ranked: pl.DataFrame, network: pl.DataFrame
) -> None:
    dc = pytest.importorskip("decoupler")
    result = gsea(ranked, network, n_permutations=1)
    for group in ("a", "b"):
        scores, _ = dc.mt.gsea(_row(ranked, group), network.to_pandas(), times=0)
        frame = result.filter(group=group)
        assert set(frame["source"]) == set(scores.columns)
        np.testing.assert_allclose(
            frame["enrichment_score"].to_numpy(),
            scores.loc[group, frame["source"].to_list()].to_numpy(),
            rtol=0,
            atol=tolerance("gsea.enrichment_score"),
        )


def test_gsea_p_values_agree_with_decoupler(
    ranked: pl.DataFrame, network: pl.DataFrame
) -> None:
    dc = pytest.importorskip("decoupler")
    times, ours = 2000, 20_000
    row = _row(ranked, "b")
    result = gsea(ranked.filter(group="b"), network, n_permutations=ours)
    limit = tolerance("gsea.p_value_deviations")
    for found in result.iter_rows(named=True):
        # One set at a time: decoupler returns corrected p-values only.
        one = network.filter(source=found["source"]).to_pandas()
        scores, p_values = dc.mt.gsea(row, one, times=times)
        p = found["p_value"]
        # About half of the random scores have the sign of the set's, at least a third here.
        deviation = math.sqrt(p * (1 - p) * (3 / times + 3 / ours))
        assert abs(p - p_values.iloc[0, 0]) <= limit * deviation + 3 / times, found[
            "source"
        ]
        assert found["normalized_score"] == pytest.approx(
            scores.iloc[0, 0], rel=tolerance("gsea.normalized_score")
        )


def _walk(statistics: list[float], places: tuple[int, ...]) -> float:
    """The enrichment score by its definition; the statistics are sorted and all different."""
    total = sum(abs(statistics[place]) for place in places)
    height, highest, lowest = 0.0, 0.0, 0.0
    for place, statistic in enumerate(statistics):
        if place in places:
            height += abs(statistic) / total
        else:
            height -= 1 / (len(statistics) - len(places))
        highest, lowest = max(highest, height), min(lowest, height)
    return highest if highest > -lowest else lowest


def test_permutations_agree_with_every_possible_set() -> None:
    statistics = [5.0, 4.2, 3.1, 2.5, 1.9, 0.7, -0.2, -1.1, -2.3, -3.7, -4.4]
    genes = [str(number) for number in range(len(statistics))]
    table = pl.DataFrame({"feature_id": genes, "statistic": statistics})
    every = [_walk(statistics, places) for places in combinations(range(len(genes)), 3)]
    sets = {"top": (0, 1, 3), "bottom": (6, 9, 10), "spread": (2, 5, 8)}
    result = gsea(table, _network(sets), min_targets=3, n_permutations=100_000)
    for name, places in sets.items():
        score = _walk(statistics, places)
        same = [value for value in every if (value >= 0) == (score >= 0)]
        found = result.row(by_predicate=pl.col("source") == name, named=True)
        assert found["enrichment_score"] == pytest.approx(score, abs=1e-12)
        assert found["normalized_score"] == pytest.approx(
            score / abs(np.mean(same)), rel=0.02
        )
        expected = np.mean([abs(value) >= abs(score) - 1e-9 for value in same])
        assert found["p_value"] == pytest.approx(expected, abs=0.01)


def test_random_sets_are_seldom_significant() -> None:
    """The p-values of sets drawn at random are spread evenly, in a ranking with ties too."""
    rng = np.random.default_rng(5)
    statistic = np.round(rng.normal(0, 2, N_GENES))
    table = pl.DataFrame({"feature_id": GENES, "statistic": statistic})
    sets = {str(number): rng.choice(GENES, 40, replace=False) for number in range(1000)}
    p_values = gsea(table, _network(sets))["p_value"]
    for level in (0.05, 0.25, 0.5):
        # 5 standard deviations of 1000 draws.
        slack = 5 * math.sqrt(level * (1 - level) / 1000)
        assert abs((p_values <= level).mean() - level) < slack  # pyright: ignore


def test_gsea_depends_on_its_seed_alone(
    ranked: pl.DataFrame, network: pl.DataFrame
) -> None:
    result = gsea(ranked, network, seed=3, threads=1)
    assert gsea(ranked, network, seed=3, threads=5).equals(result)
    assert not gsea(ranked, network, seed=4).equals(result)
    # Neither the order of the rows nor the other groups and sets.
    shuffled = gsea(
        ranked.sample(fraction=1, shuffle=True, seed=0), network.reverse(), seed=3
    )
    columns = ["group", "source"]
    assert shuffled.sort(columns).equals(result.sort(columns))
    some = network.filter(pl.col("source").is_in(["up", "set 03"]))
    alone = gsea(ranked.filter(group="a"), some, seed=3).drop("adjusted_p_value")
    same = result.filter(pl.col("source").is_in(["up", "set 03"]), group="a")
    assert alone.equals(same.drop("adjusted_p_value"))


def test_equal_statistics_have_no_order() -> None:
    table = pl.DataFrame(
        {"feature_id": list("abcdef"), "statistic": [2, 1, 1, 1, 1, -1]}
    )
    for genes in ("ab", "ac", "ae"):
        found = gsea(table, _network({"s": genes}), min_targets=2, n_permutations=5)
        # Up 2/3, then up 1/3 and down 3/4 together: never read inside the four equal ones.
        assert found["enrichment_score"].item() == pytest.approx(2 / 3)
        assert found["leading_edge"].item().to_list() == ["a"]


def test_genes_that_were_not_tested() -> None:
    """A null or a NaN is no statistic and no answer; the expression's logic cannot hide it."""
    table = pl.DataFrame(
        {
            "feature_id": list("abcdefgh"),
            "statistic": [5.0, 4.0, None, float("nan"), 1.0, -1.0, -2.0, -3.0],
            "p": [0.01, 0.01, None, float("nan"), 0.5, 0.5, 0.5, 0.5],
            "change": [3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    sets = _network({"s": "abcd"})
    found = gsea(table, sets, min_targets=2, n_permutations=10)
    assert found["n_targets"].item() == 2
    # c gives null (null & true) and d false (null & false): neither was tested.
    selected = (pl.col("p") < 0.05) & (pl.col("change") > 1)
    found = over_representation(table, sets, selected=selected, min_targets=2)
    assert found.select("n_targets", "n_selected", "n_background").row(0) == (2, 2, 6)
    filled = table.with_columns(pl.col("p").fill_nan(1).fill_null(1))
    found = over_representation(filled, sets, selected=selected, min_targets=2)
    assert found.select("n_targets", "n_selected", "n_background").row(0) == (4, 2, 8)


def test_a_list_of_genes_and_its_background() -> None:
    genes = pl.DataFrame({"feature_id": ["a", "b", "c"]})
    sets = _network({"s": "abxy"})
    found = over_representation(
        genes, sets, background=pl.Series(list("abcdefghxy")), min_targets=1
    )
    assert found.columns[0] == "source"
    assert found.select("n_overlap", "n_targets", "n_selected", "n_background").row(
        0
    ) == (2, 4, 3, 10)
    assert found["overlap"].item().to_list() == ["a", "b"]
    small = over_representation(
        genes, sets, background=list("abc") + ["x"], min_targets=1
    )
    assert small["p_value"].item() > found["p_value"].item()
    with pytest.raises(cytoplex.PlanError, match="1 selected genes are not in it"):
        over_representation(genes, sets, background=list("abxy"), min_targets=1)


def test_groups_keep_their_column_and_values() -> None:
    table = pl.DataFrame(
        {
            "cluster": [10, 10, 10, 2, 2, 2],
            "feature_id": list("abcabc"),
            "statistic": [3.0, 2.0, -1.0, -3.0, -2.0, 1.0],
        }
    )
    sets = _network({"s": "ab"})
    found = gsea(table, sets, groupby="cluster", min_targets=2, n_permutations=10)
    assert found["cluster"].to_list() == [10, 2]
    assert found["cluster"].dtype == table["cluster"].dtype
    assert found["enrichment_score"].to_list() == pytest.approx([1.0, -1.0])
    assert found["leading_edge"].to_list() == [["a", "b"], ["a", "b"]]
    floats = table.with_columns(cluster=pl.Series([math.nan] * 3 + [1.0] * 3))
    found = gsea(floats, sets, groupby="cluster", min_targets=2, n_permutations=10)
    assert found["cluster"].is_nan().to_list() == [True, False]
    kinds = pl.Enum(["x", "y"])
    enum = table.with_columns(group=pl.Series([*"yyyxxx"], dtype=kinds))
    found = gsea(enum, sets, min_targets=2, n_permutations=10)
    assert found["group"].to_list() == ["y", "x"]
    assert found["group"].dtype == kinds


TABLE = pl.DataFrame(
    {
        "group": ["A"] * 4,
        "feature_id": list("abcd"),
        "statistic": [2.0, 1.0, -1.0, -2.0],
    }
)
SETS = _network({"s": "ab"})


@pytest.mark.parametrize(
    ("table", "network", "arguments", "message"),
    [
        (TABLE.drop("statistic"), SETS, {}, "'statistic'.*no such column"),
        (TABLE.with_columns(statistic=pl.lit("x")), SETS, {}, "not hold numbers"),
        (TABLE.with_columns(statistic=math.inf), SETS, {}, "4 genes is infinite"),
        (TABLE, SETS, {"feature": "symbol"}, "feature='symbol'.*no such column"),
        (TABLE.with_columns(feature_id=None), SETS, {}, "dtype Null"),
        (TABLE.with_columns(group=pl.lit(None, pl.String)), SETS, {}, "holds a null"),
        (TABLE, SETS, {"groupby": "cluster"}, "groupby='cluster'.*no such column"),
        (
            TABLE.rename({"group": "source"}),
            SETS,
            {"groupby": "source"},
            "column of that name",
        ),
        (pl.concat([TABLE, TABLE]), SETS, {}, "the table has 2 targets.*several rows"),
        (TABLE, pl.concat([SETS, SETS]), {}, "'s' -> 'a'.*more than once"),
        (TABLE, SETS.drop("target"), {}, "'target'.*no such column"),
        (TABLE, SETS, {"min_targets": 3}, "no set has 3 or more targets"),
        (TABLE, SETS, {"max_targets": 1}, "max_targets=1.*too small"),
        (TABLE, SETS, {"max_targets": 2.5}, "not an int"),
        (TABLE, SETS, {"n_permutations": 0}, "n_permutations=0.*too small"),
        (TABLE, SETS, {"n_permutations": 2**62}, "an int from 1 to 10000000"),
        (TABLE.with_columns(group=[[1]] * 4), SETS, {}, "values are no labels"),
        (TABLE, SETS, {"seed": -1}, "seed=-1"),
        (TABLE, SETS, {"threads": 0}, "threads=0"),
        (TABLE.clear(), SETS, {}, "no set has"),
    ],
)
def test_gsea_refuses(
    table: pl.DataFrame, network: pl.DataFrame, arguments: dict[str, Any], message: str
) -> None:
    given: dict[str, Any] = {"min_targets": 2, **arguments}
    with pytest.raises(cytoplex.PlanError, match="CP-E215") as error:
        gsea(table, network, **given)
    assert error.match(message)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "every gene of the table is selected"),
        ({"selected": pl.col("nope") > 1}, "Polars cannot compute it"),
        ({"selected": pl.col("statistic")}, "it gives Float64"),
        ({"selected": pl.all_horizontal(cs.float() > 1)}, "not name each column"),
        ({"selected": pl.any_horizontal(pl.col("^s.*$") > 1)}, "not name each column"),
        (
            {"selected": (cs.by_name("statistic") > 1) & (pl.col("statistic") > 0)},
            "not name each column",
        ),
        ({"background": "abcd"}, "one str"),
        ({"background": ["a", None]}, "not a str"),
    ],
)
def test_over_representation_refuses(arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(cytoplex.PlanError, match="CP-E215") as error:
        over_representation(TABLE, SETS, min_targets=2, **arguments)
    assert error.match(message)


def test_other_types_are_refused() -> None:
    lazy: Any = TABLE.lazy()
    with pytest.raises(cytoplex.ExpressionError, match=r"CP-E205.*collect\(\)"):
        gsea(lazy, SETS)
    with pytest.raises(cytoplex.ExpressionError, match="CP-E205"):
        gsea(TABLE, lazy)
    condition: Any = "statistic > 1"
    with pytest.raises(cytoplex.ExpressionError, match="CP-E205"):
        over_representation(TABLE, SETS, selected=condition)


@pytest.fixture(scope="module")
def markers(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    """Every gene of pbmc3k tested in each cluster, with its symbol."""
    pytest.importorskip("anndata")
    from fixtures.interop import to_anndata
    from fixtures.registry import load_fixture

    folder: Path = tmp_path_factory.mktemp("enrichment")
    to_anndata(load_fixture("pbmc3k")).write_h5ad(folder / "source.h5ad")
    cytoplex.convert(folder / "source.h5ad", folder / "store.cpx")
    atlas = (
        cytoplex.scan(folder / "store.cpx")
        .with_default_layer("counts")
        .filter(cytoplex.qc.cells_detected() >= 3, axis="features")
        .normalize_total(1e4)
        .log1p()
        .pca(n_components=30, seed=0)
        .neighbors(n_neighbors=15)
        .leiden(resolution=0.5, seed=0)
        .collect()
    )
    symbols = atlas.features.to_polars().select(
        "feature_id", pl.col("symbol").cast(pl.String)
    )
    return (
        atlas.rank_genes_groups("leiden")
        .collect()
        .join(symbols, on="feature_id", maintain_order="left")
    )


def test_pbmc3k_clusters_have_the_sets_of_their_cell_types(
    markers: pl.DataFrame,
) -> None:
    network = _network({name: genes.split() for name, genes in IMMUNE_SETS.items()})
    selected = (pl.col("adjusted_p_value") < 0.05) & (pl.col("log_fold_change") > 1)
    listed = over_representation(markers, network, selected=selected, feature="symbol")
    scored = gsea(markers, network, feature="symbol")
    assert set(listed["n_background"]) == {
        markers.filter(group="0")["symbol"].n_unique()
    }

    def group_of(gene: str) -> str:
        """The cluster a marker is highest in."""
        return markers.filter(symbol=gene).sort("statistic")["group"][-1]

    for gene, expected in [
        ("CD79A", "B cell"),
        ("CD14", "Monocyte"),
        ("GNLY", "NK cell"),
        ("IL7R", "T cell"),
    ]:
        group = group_of(gene)
        best = listed.filter(group=group).row(0, named=True)
        assert best["source"] == expected
        assert best["adjusted_p_value"] < 1e-3
        top = scored.filter(group=group).sort("normalized_score", descending=True)
        assert top.filter(source=expected)["adjusted_p_value"].item() < 0.05
        assert expected in top["source"][:2].to_list()
    monocytes = scored.filter(group=group_of("CD14"), source="T cell")
    assert monocytes["normalized_score"].item() < -1
