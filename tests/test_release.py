"""Release rules (task 10.6): the version check, the store read policy, the workflow.

The read policy (docs/release.md, "Reading older stores"): before 1.0 cytoplex reads
exactly the format versions it lists and refuses every other one, older or newer, with
CP-E115 before reading anything.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType

import cytoplex as cp
import polars as pl
import pytest
from polars.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    """Import ``scripts/<name>.py`` by path (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


release_version = _load_script("release_version")
wheel_smoke = _load_script("wheel_smoke")


def _supported_format_versions() -> list[str]:
    """The versions in `SUPPORTED_FORMAT_VERSIONS`, read from the Rust source."""
    source = (ROOT / "crates/cytoplex-store/src/store_version.rs").read_text("utf-8")
    constants = dict(re.findall(r'pub const (\w+): &str = "([^"]+)";', source))
    listed = re.search(
        r"pub const SUPPORTED_FORMAT_VERSIONS: &\[&str\] =\s*&\[([^\]]*)\];", source
    )
    assert "FORMAT_VERSION" in constants and listed is not None
    return [
        constants.get(item.strip(), item.strip().strip('"'))
        for item in listed.group(1).split(",")
        if item.strip()
    ]


# --- version check -----------------------------------------------------------------

CHANGELOG = "# Changelog\n\n## [Unreleased]\n\n## [0.3.1] - 2027-01-05\n\n- Fixed.\n"
LICENCES = ["Cargo.toml", "LICENSE-APACHE", "LICENSE-MIT"]


def test_release_version_reads_the_workspace_version() -> None:
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    assert release_version.workspace_version(text) == cp.__version__


def test_release_version_accepts_a_dated_section_and_matching_tag() -> None:
    assert release_version.problems("0.3.1", CHANGELOG, None, LICENCES) == []
    assert release_version.problems("0.3.1", CHANGELOG, "v0.3.1", LICENCES) == []


@pytest.mark.parametrize("tag", ["0.3.1", "v0.3.2", "v0.3.1-rc1", "release-0.3.1"])
def test_release_version_refuses_a_tag_that_is_not_v_version(tag: str) -> None:
    found = release_version.problems("0.3.1", CHANGELOG, tag, LICENCES)
    assert len(found) == 1
    assert f"tag '{tag}' does not match" in found[0]
    assert "'v0.3.1'" in found[0]


@pytest.mark.parametrize(
    "version", ["0.3", "01.3.1", "0.3.1-rc.1", "0.3.1+build", "v0.3.1"]
)
def test_release_version_refuses_a_non_semver_version(version: str) -> None:
    changelog = f"## [{version}] - 2027-01-05\n"
    found = release_version.problems(version, changelog, None, LICENCES)
    expected = (
        f"version '{version}' is not MAJOR.MINOR.PATCH (no leading zeros, "
        "no pre-release or build suffix)"
    )
    assert found == [expected]


@pytest.mark.parametrize(
    "changelog",
    [
        "## [Unreleased]\n",
        "## [0.3.1]\n",
        "## [0.3.1] - soon\n",
        "## [0.3.10] - 2027-01-05\n",
        "### [0.3.1] - 2027-01-05\n",
    ],
)
def test_release_version_needs_a_dated_changelog_section(changelog: str) -> None:
    found = release_version.problems("0.3.1", changelog, "v0.3.1", LICENCES)
    assert len(found) == 1
    assert "CHANGELOG.md has no section '## [0.3.1] - YYYY-MM-DD'" in found[0]


def test_release_version_reads_version_past_arrays_and_comments() -> None:
    text = (
        '[workspace]\nmembers = ["crates/*"]\nversion = "9.9.9"\n\n'
        '[workspace.package]  # shared\nauthors = ["a [b]"]\nversion = "1.2.3"\n'
        '[profile.dev]\nversion = "0.0.0"\n'
    )
    assert release_version.workspace_version(text) == "1.2.3"
    with pytest.raises(ValueError, match="no \\[workspace.package\\] version"):
        release_version.workspace_version('[workspace]\nversion = "1.0.0"\n')


def test_release_version_refuses_an_impossible_date() -> None:
    found = release_version.problems(
        "0.3.1", "## [0.3.1] - 2027-13-40\n", None, LICENCES
    )
    assert found == ["CHANGELOG.md dates 0.3.1 '2027-13-40', no date"]


def test_release_version_needs_the_licence_texts() -> None:
    found = release_version.problems("0.3.1", CHANGELOG, None, ["LICENSE-MIT"])
    assert len(found) == 1
    assert found[0].startswith("no LICENSE-APACHE at the repo root")


def test_release_version_main_prints_problems_and_fails(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert release_version.main(["--tag", "v999.0.0"]) == 1
    assert "tag 'v999.0.0' does not match" in capsys.readouterr().err


# --- store read policy -------------------------------------------------------------


@pytest.fixture(scope="module")
def written_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real store written by this cytoplex (from the smoke test's synthetic matrix)."""
    directory = tmp_path_factory.mktemp("release_store")
    wheel_smoke._write_synthetic(directory / "matrix")
    store = directory / "current.cpx"
    cp.convert(directory / "matrix", store, layout="folder")
    return store


def _store_at_version(source: Path, target: Path, version: str) -> Path:
    """Copy ``source`` and set the copy's root ``format_version`` to ``version``."""
    shutil.copytree(source, target)
    root = target / "zarr.json"
    metadata = json.loads(root.read_text(encoding="utf-8"))
    metadata["attributes"]["cytoplex"]["format_version"] = version
    root.write_text(json.dumps(metadata), encoding="utf-8")
    return target


def test_the_newest_version_is_written_only_with_images(written_store: Path) -> None:
    metadata = json.loads((written_store / "zarr.json").read_text(encoding="utf-8"))
    written = metadata["attributes"]["cytoplex"]["format_version"]
    # 0.4 is for stores with tissue images (docs/format.md section 11).
    assert _supported_format_versions()[-2:] == [written, "0.4"]
    assert written == "0.3"
    assert cp.scan(written_store).count_cells() == wheel_smoke.N_CELLS


# "0.0" is older than any version cytoplex has written, "0.5" newer; "1.0" and "1.1" are
# what a 1.x cytoplex writes. Before 1.0 every one of them is refused.
@pytest.mark.parametrize("version", ["0.0", "0.5", "1.0", "1.1", "0.01", "1"])
def test_unread_format_versions_are_refused_with_ky_e115(
    written_store: Path, tmp_path: Path, version: str
) -> None:
    if version in _supported_format_versions():
        pytest.skip(f"{version} is read by this cytoplex")
    store = _store_at_version(written_store, tmp_path / "other.cpx", version)
    supported = ", ".join(f"'{v}'" for v in _supported_format_versions())
    with pytest.raises(cp.FormatVersionError) as caught:
        cp.scan(store)
    assert caught.value.code == "CP-E115"
    assert isinstance(caught.value, ValueError)
    message = str(caught.value)
    assert f"has format_version '{version}'" in message
    assert f"this cytoplex reads only {supported}" in message
    # Refusing is read-only: the store is left as it was (docs/release.md).
    root = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    assert root["attributes"]["cytoplex"]["format_version"] == version


FORMAT_0_1 = ROOT / "tests" / "fixtures" / "stores" / "format_0_1"


def test_a_format_0_1_store_gives_what_its_source_gives_today(tmp_path: Path) -> None:
    """A store written by the 0.1 writer (``uint32`` indices, task 10.4) still reads.

    ``store.cpx`` was written from ``source.h5ad`` by cytoplex at ``514becb`` (64-cell by
    16-feature tiles); the same source converted now is a store of today's format. A plan over each
    gives the same frame, and reading leaves the old store at 0.1.
    """
    old = FORMAT_0_1 / "store.cpx"
    new = tmp_path / "new.cpx"
    cp.convert(FORMAT_0_1 / "source.h5ad", new, layout="folder")

    def version(store: Path) -> str:
        root = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
        return str(root["attributes"]["cytoplex"]["format_version"])

    assert version(old) == "0.1"
    assert version(new) == "0.3"

    def run(store: Path) -> pl.DataFrame:
        atlas = (
            cp.scan(store)
            .with_default_layer("counts")
            .normalize_total(target_sum=1e4)
            .log1p()
            .highly_variable_genes(n_top_genes=10)
        )
        features = ["ENSG00000", "ENSG00017", "ENSG00039"]
        frame = atlas.pull_features(features, layer="log1p")
        umi = cp.scan(store).pull_features(features, layer="umi")
        return frame.join(umi, on="cell_id", suffix="_umi")

    assert run(old).equals(run(new))
    assert version(old) == "0.1"


FORMAT_0_2 = ROOT / "tests" / "fixtures" / "stores" / "format_0_2" / "store.cpx"


def test_a_format_0_2_store_gives_what_its_steps_give_today(tmp_path: Path) -> None:
    """A store of the last 0.2 writer (cytoplex 0.3.0) still reads, every kind of member.

    A pipeline over the 0.1 fixture wrote it, one of its layers copied from there. The
    same steps, run today, give a 0.3 store with the same values; only the feature columns
    computed from the cells are marked there. Its recorded plan is plan JSON version 1,
    which is refused (issue 74) without keeping the store from opening.
    """
    before = {p: p.read_bytes() for p in FORMAT_0_2.rglob("*") if p.is_file()}
    new = tmp_path / "new.cpx"
    old_atlas = cp.scan(FORMAT_0_2)
    with pytest.raises(cp.LineageError, match=r"CP-E304.*version 1") as refused:
        old_atlas.provenance()
    assert "reads only version 2" in str(refused.value)
    means = cp.qc.feature_mean_counts
    (
        cp.scan(FORMAT_0_2.parents[1] / "format_0_1" / "store.cpx")
        .with_default_layer("counts")
        .with_cells(total=cp.qc.total_counts())
        .with_features(n_detected=cp.qc.cells_detected())
        .normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
        .with_features(two_layers=means(layer="counts") + means(layer="log1p"))
        .highly_variable_genes(layer="log1p", n_top_genes=10)
        .pca(
            layer="log1p",
            into="X_pca",
            n_components=5,
            seed=0,
            features=cp.feature_column("highly_variable"),
        )
        .neighbors("X_pca", n_neighbors=5, search="exact", seed=1)
        .leiden(graph="connectivities", seed=2, into="leiden")
        .sink_zarr(new, layout="folder")
    )
    new_atlas = cp.scan(new)

    def root(store: Path) -> str:
        metadata = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
        return str(metadata["attributes"]["cytoplex"]["format_version"])

    def marks(store: Path, axis: str) -> list[str]:
        schema = json.loads((store / "schema.json").read_text(encoding="utf-8"))
        columns = schema[axis]["columns"]
        return [column["name"] for column in columns if "from_cells" in column]

    assert (root(FORMAT_0_2), root(new)) == ("0.2", "0.3")
    hvg = ["highly_variable", "means", "dispersions", "dispersions_norm"]
    assert (marks(FORMAT_0_2, "genes"), marks(new, "features")) == (
        [],
        ["two_layers", *hvg],
    )
    assert_frame_equal(old_atlas.cells.to_polars(), new_atlas.cells.to_polars())
    assert_frame_equal(old_atlas.features.to_polars(), new_atlas.features.to_polars())
    for layer in ("counts", "umi", "normalized", "log1p"):
        old_layer = old_atlas.layer(layer).to_scipy()
        assert abs(old_layer - new_atlas.layer(layer).to_scipy()).max() <= 1e-6
    for name in ("X_pca", "X_pca_loadings"):
        old_rows = old_atlas.embedding(name).to_numpy()
        new_rows = new_atlas.embedding(name).to_numpy()
        assert abs(old_rows - new_rows).max() < 1e-3
    for name in ("distances", "connectivities"):
        old_graph = old_atlas.graph(name).to_scipy()
        assert abs(old_graph - new_atlas.graph(name).to_scipy()).max() < 1e-3
    # Nothing marks the unmarked columns of an old store; those with lineage are left out.
    kept = old_atlas.aggregate("group", layer="counts").features.names()
    assert kept == ["feature_id", "symbol", "two_layers", *hvg]
    kept = new_atlas.aggregate("group", layer="counts").features.names()
    assert kept == ["feature_id", "symbol"]
    assert before == {p: p.read_bytes() for p in FORMAT_0_2.rglob("*") if p.is_file()}


def test_release_md_reads_table_matches_the_store_reader() -> None:
    text = (ROOT / "docs" / "release.md").read_text(encoding="utf-8")
    rows = re.findall(
        r"^\| (\d+\.\d+)\.x( \(not released yet\))? \| ([\d., ]+) \| ([\d., ]+) \|$",
        text,
        re.MULTILINE,
    )
    assert rows, "docs/release.md has no 'cytoplex | Writes | Reads' rows"
    series, unreleased, writes, reads = rows[-1]
    supported = _supported_format_versions()
    # The last row is this version's, or the next release's until its version is set.
    released = cp.__version__.rsplit(".", 1)[0]
    if unreleased:
        assert [int(n) for n in series.split(".")] > [
            int(n) for n in released.split(".")
        ]
        assert released in [row[0] for row in rows]
    else:
        assert series == released
    # The newest only for stores with images, the one before for the others.
    assert [v.strip() for v in writes.split(",")] == supported[-2:]
    assert [v.strip() for v in reads.split(",")] == supported


def test_changelog_names_the_format_versions_of_the_next_release() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    top = text.split("\n## [", 2)[1]
    supported = _supported_format_versions()
    reads = ", ".join(f'"{v}"' for v in supported)
    assert f'writes `format_version` "{supported[-1]}", reads {reads}' in top


# --- release workflow --------------------------------------------------------------


def test_release_workflow_publishes_every_ci_wheel() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    wheels_job = ci.split("\n  wheels:\n", 1)[1].split("\n  gpu:\n", 1)[0]
    targets = re.findall(r"- \{ os: [\w.-]+, target: \w+", wheels_job)
    assert len(targets) == 6
    assert f'cp310-abi3-*.whl | wc -l)" -eq {len(targets)}' in release
    # CI is called by the release (tags) and runs by hand, never on its own on a tag.
    assert "  workflow_call:\n" in ci and "tags:" not in ci.split("\njobs:", 1)[0]
    assert "uses: ./.github/workflows/ci.yml" in release


def test_release_workflow_publishes_to_pypi_only_from_a_tag() -> None:
    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    publish = release.split("\n  publish:\n", 1)[1]
    assert "id-token: write" in publish
    assert "password:" not in publish and "secrets." not in release
    pypi, testpypi = publish.split("- name: publish to PyPI\n", 1)[1].split(
        "- name: publish to TestPyPI\n"
    )
    assert "if: github.event_name == 'push'" in pypi
    assert "repository-url" not in pypi
    assert "if: github.event_name == 'workflow_dispatch'" in testpypi
    assert "repository-url: https://test.pypi.org/legacy/" in testpypi
    assert 'tags: ["v*"]' in release.split("\njobs:", 1)[0]


def test_pyproject_declares_the_runtime_dependencies() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = text.split("\n[project]\n", 1)[1].split("\n[", 1)[0]
    dependencies = re.search(
        r"^dependencies = \[(.*?)^\]", project, re.MULTILINE | re.DOTALL
    )
    assert dependencies is not None
    names = re.findall(r'"([a-z]+)>=', dependencies.group(1))
    # What crates/cytoplex-py imports at run time (polars, numpy, scipy.sparse).
    assert names == ["numpy", "polars", "scipy"]
    bindings = "".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "crates/cytoplex-py/src").rglob("*.rs")
    )
    for name in names:
        assert re.search(rf'import\("{name}[".]', bindings), name


def test_the_dependency_floors_are_what_ci_installs() -> None:
    # Issue 71: the floors were versions nobody had tested.
    script = _load_script("floor_tests")
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert list(script.floors(text)) == ["numpy", "polars", "scipy"]
    for wrong in ('"numpy"', '"numpy>=2,<3"', '"numpy==2.2"'):
        with pytest.raises(ValueError, match="name>=version"):
            script.floors(f"[project]\ndependencies = [\n    {wrong},\n]\n")
    for name in script.TESTS:
        assert (ROOT / "tests" / f"test_{name}.py").is_file(), name
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = ci.split("\n  floors:\n", 1)[1].split("\n  gpu:\n", 1)[0]
    assert "needs: wheels" in job
    assert "scripts/floor_tests.py dist/*.whl" in job
