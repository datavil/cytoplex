"""Tasks 9.1, 9.2, 9.6, 9.9 and 9.10: ``on(device=...)``, the device of every step in
``explain()``, ``log1p`` on a GPU (9.2: within 1e-6 relative of the CPU, noted in
``explain()``), the fallback rules once some steps have GPU kernels (9.6): ``auto``
puts a chain's steps on a GPU or the CPU one by one, says why at each CPU step and
names each GPU step's block moves (``cpu->metal->cpu``: blocks live on the host
between steps); a named GPU without a kernel for one step refuses the whole run with
``CP-E501``, never the CPU; and 9.9: ``provenance.json`` records the request, the
devices found and each step's device; 9.10: a ``with_cells`` or ``filter`` on QC
metrics runs on a GPU (counts: the CPU's bits). Task 12.7: ``auto`` keeps every step off
Metal (each Metal kernel measured slower than the CPU) and says so
(``auto: cpu faster than metal``); ``device="metal"`` still runs them.

The devices found depend on the machine and on the build (the default wheel has no GPU
feature, so it finds only the CPU); the tests read them from ``explain(format="json")``
and check the rules for whatever was found. Every machine (no GPU, Metal, CUDA) is
covered by the Rust tests with an injected probe (``crates/cytoplex-plan/tests/it/devices.rs``).
"""

import gzip
import json
from pathlib import Path
from typing import Literal

import cytoplex
import cytoplex.qc
import numpy as np
import pytest
from cytoplex import _cytoplex
from polars.testing import assert_frame_equal


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A 2-cell, 3-feature store with a ``counts`` layer."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n3 1 1\n2 2 7\n"
    )
    (source / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    features = b"ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\nENSG03\tMS4A1\tGene Expression\n"
    (source / "features.tsv.gz").write_bytes(gzip.compress(features))
    target = tmp_path / "pbmc.cpx"
    cytoplex.convert(source, target, layer="counts", layout="folder")
    return target


def _auto_gpu(found: str) -> tuple[str | None, str]:
    """The GPU ``auto`` runs kernel steps on, and the note of a kernel step it keeps on
    the CPU, for the devices ``found`` (``explain``'s ``found``).

    Parameters
    ----------
    found : str
        The devices found, such as ``"cpu"`` or ``"cpu, metal"``.

    Returns
    -------
    tuple[str | None, str]
        The GPU (``None``: none, or Metal, which ``auto`` leaves to the CPU since 12.7)
        and the note a step with a GPU kernel shows when it stays on the CPU.
    """
    gpu = found.split(", ")[1] if found != "cpu" else None
    if gpu is None:
        return None, "auto: no gpu found"
    if gpu == "metal":
        return None, "auto: cpu faster than metal"
    return gpu, "within 1e-6 of cpu"


def _plan(store: Path, device: str) -> _cytoplex.Atlas:
    return cytoplex.scan(store).log1p(layer="counts", into="log").on(device=device)  # pyright: ignore[reportArgumentType]


def test_explain_names_the_device_of_every_step(store: Path) -> None:
    explained = _plan(store, "auto").explain(format="json")
    device = explained["optimized"]["device"]
    assert device["requested"] == "auto"
    found = device["found"]
    assert found.startswith("cpu")
    # log1p has a GPU kernel (9.2): on the first GPU found that auto picks, noted;
    # else the CPU, saying why.
    gpu, note = _auto_gpu(found)
    device_name = gpu or "cpu"
    nodes = {node["name"]: node for node in explained["optimized"]["nodes"]}
    assert set(nodes) == {
        "LOG1P",
        "SCAN",
    }  # `on` runs nothing: not in the optimized plan
    for host in ("SCAN",):
        assert (nodes[host]["device"], nodes[host]["device_note"]) == ("cpu", None)
    log1p_node = nodes["LOG1P"]
    assert (log1p_node["device"], log1p_node["device_note"]) == (device_name, note)
    text = _plan(store, "auto").explain()
    assert f"\n  device auto (found: {found})\n" in text
    log1p = next(
        line for line in text.splitlines() if " LOG1P " in line and "[device" in line
    )
    assert f"[device={device_name} ({note}) passes=1" in log1p
    # A CPU plan prints no device line and no note.
    cpu = _plan(store, "cpu").explain()
    assert "\n  device " not in cpu
    assert "(auto" not in cpu
    assert _plan(store, "auto").estimate()["device"] == "auto"


def test_auto_runs_on_the_cpu_with_the_same_bits(store: Path) -> None:
    results = [
        _plan(store, device).layer("log").to_dense(max_bytes=1_000)
        for device in ("cpu", "auto")
    ]
    assert results[0].dtype == results[1].dtype
    found = _plan(store, "auto").explain(format="json")["optimized"]["device"]["found"]
    if _auto_gpu(found)[0] is None:
        np.testing.assert_array_equal(results[0], results[1])
    else:
        # On a GPU (9.2): within 1e-6 relative, not the same bits.
        np.testing.assert_allclose(results[1], results[0], rtol=1e-6, atol=0)


@pytest.mark.parametrize("device", ["cuda", "metal", "wgpu"])
def test_a_named_gpu_runs_log1p_or_is_refused_first(store: Path, device: str) -> None:
    plan = _plan(store, device)
    explained = plan.explain(format="json")
    log1p = next(
        node for node in explained["optimized"]["nodes"] if node["name"] == "LOG1P"
    )
    if log1p["device_note"] == "within 1e-6 of cpu":
        # The GPU was found: log1p runs there (9.2), within 1e-6 of the CPU.
        on_gpu = plan.layer("log").to_dense(max_bytes=1_000)
        on_cpu = _plan(store, "cpu").layer("log").to_dense(max_bytes=1_000)
        np.testing.assert_allclose(on_gpu, on_cpu, rtol=1e-6, atol=0)
        return
    with pytest.raises(cytoplex.DeviceError) as raised:
        plan.collect()
    if log1p["device_note"] == "not found: CP-E504 when run":
        assert raised.value.code == "CP-E504"
        assert f"device '{device}'" in str(raised.value)
        assert f"(found: {explained['optimized']['device']['found']})" in str(
            raised.value
        )
    else:
        pytest.fail(f"unexpected note {log1p['device_note']!r}: {raised.value}")


def test_the_device_is_part_of_the_plan(store: Path) -> None:
    plan = _plan(store, "auto")
    assert '"method": "on"' in plan.to_json() or '"method":"on"' in plan.to_json()
    assert cytoplex.from_json(plan.to_json()).explain() == plan.explain()
    assert str(plan).splitlines()[0] == 'ON_DEVICE "auto"'
    with pytest.raises(cytoplex.PlanError) as raised:
        cytoplex.scan(store).on(device="gpu")  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E215"
    assert "'cpu', 'auto', 'cuda', 'wgpu' or 'metal'" in str(raised.value)


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_provenance_records_the_device_the_run_used(
    store: Path, tmp_path: Path, device: str
) -> None:
    plan = _plan(store, device)
    target = tmp_path / f"{device}.cpx"
    plan.sink_zarr(target, threads=1, layout="folder")
    provenance = json.loads((target / "provenance.json").read_text())
    # The resolved device, not the request: every step ran where explain() said.
    explained = plan.explain(format="json")
    ran = {node["device"] for node in explained["optimized"]["nodes"]}
    gpus = ran - {"cpu"}
    # A GPU only where `auto` put log1p on one (9.2): provenance names it.
    assert len(gpus) <= 1 and (device == "auto" or not gpus)
    assert provenance["device"] == (gpus.pop() if gpus else "cpu")
    # The request is the plan's `on` step, which provenance() rebuilds.
    steps = [node["step"] for node in provenance["plan"]["nodes"]]
    assert {"method": "on", "device": device} in steps
    rebuilt = cytoplex.scan(target).provenance()
    assert rebuilt.explain(format="json")["optimized"]["device"]["requested"] == device


@pytest.mark.parametrize("device", ["cpu", "auto", "metal"])
@pytest.mark.parametrize("position", ["before", "after", "both"])
def test_the_last_on_holds_across_an_aggregate(
    store: Path, tmp_path: Path, position: str, device: Literal["cpu", "auto", "metal"]
) -> None:
    # Issue 27: an `on` before an aggregate was forgotten by the steps after it, and
    # one after it did not reach the steps before it.
    atlas = cytoplex.scan(store).with_default_layer("counts")
    if position != "after":
        atlas = atlas.on(device=device if position == "before" else "wgpu")
    atlas = atlas.log1p(layer="counts", into="log").aggregate("cell_id", layer="log")
    if position != "before":
        atlas = atlas.on(device=device)
    plan = atlas.log1p(layer="log", into="log2")
    explained = plan.explain(format="json")["optimized"]["device"]
    assert explained["requested"] == device
    target = tmp_path / "out.cpx"
    if device == "metal" and "metal" not in explained["found"]:
        with pytest.raises(cytoplex.DeviceError) as raised:
            plan.sink_zarr(target, layout="folder")
        assert raised.value.code == "CP-E504"
        return
    plan.sink_zarr(target, layout="folder")
    provenance = json.loads((target / "provenance.json").read_text())
    assert provenance["devices"]["requested"] == device


def test_a_missing_device_after_an_aggregate_is_refused_before_reading(
    store: Path,
) -> None:
    # Issue 30: the steps before the aggregate ran first.
    atlas = cytoplex.scan(store).aggregate("cell_id", layer="counts")
    plan = atlas.log1p(layer="counts", into="log").on(device="metal")
    if "metal" in plan.explain(format="json")["optimized"]["device"]["found"]:
        pytest.skip("this build has the device")
    for array in ("indices", "data"):
        for chunk in (store / "layers" / "counts" / array / "c").rglob("*"):
            if chunk.is_file():
                chunk.write_bytes(bytes(chunk.stat().st_size))
    for run in (plan.collect, plan.layer("log").to_scipy):
        with pytest.raises(cytoplex.DeviceError) as raised:
            run()
        assert raised.value.code == "CP-E504"


def _files(store: Path) -> dict[str, bytes]:
    """Every file of ``store`` by relative path, ``provenance.json`` without ``run``."""
    files: dict[str, bytes] = {}
    for path in sorted(store.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            if path.name == "provenance.json":
                provenance = json.loads(data)
                del provenance["run"]
                data = json.dumps(provenance).encode()
            files[str(path.relative_to(store))] = data
    return files


def test_provenance_records_each_steps_device(store: Path, tmp_path: Path) -> None:
    plan = _plan(store, "auto")
    written: list[Path] = []
    for threads in (1, 4):
        target = tmp_path / f"auto-{threads}.cpx"
        plan.sink_zarr(target, threads=threads, layout="folder")
        written.append(target)
    provenance = json.loads((written[0] / "provenance.json").read_text())
    devices = provenance["devices"]
    explained = plan.explain(format="json")["optimized"]
    # The request and the devices found, as explain() gives them.
    assert list(devices) == ["requested", "found", "nodes"]
    assert devices["requested"] == "auto"
    assert devices["found"] == explained["device"]["found"]
    # Each plan node that runs: the device and note of the optimized node it ran in.
    # Nodes 0 (scan), 1 (log1p) and 3 (the sink); the `on` step (2) does no work and
    # has no optimized node, so neither explain() nor provenance places it.
    assert list(devices["nodes"]) == ["n0", "n1", "n3"]
    for node in explained["nodes"]:
        for origin in node["origin"]:
            assert devices["nodes"][f"n{origin}"] == {
                "device": node["device"],
                "device_note": node["device_note"],
            }
    # The sink writes on the CPU; `device` is the GPU of a step placed on one.
    assert devices["nodes"]["n3"] == {"device": "cpu", "device_note": None}
    gpus = {placement["device"] for placement in devices["nodes"].values()} - {"cpu"}
    assert provenance["device"] == (gpus.pop() if gpus else "cpu")
    # Byte-identical on any thread count, `run` aside (R11).
    assert _files(written[0]) == _files(written[1])


def _alternating(store: Path, device: str) -> _cytoplex.Atlas:
    """GPU maps, a filter on a feature's values (no GPU kernel), a GPU map on its output."""
    return (
        cytoplex.scan(store)
        .normalize_total(1e4, layer="counts", into="norm")
        .log1p(layer="norm", into="logn")
        .filter(cytoplex.col("ENSG01", layer="logn") >= 0)
        .normalize_total(1e4, layer="logn", into="renorm")
        .on(device=device)  # pyright: ignore[reportArgumentType]
    )


def test_auto_alternates_devices_and_says_so_at_every_step(store: Path) -> None:
    plan = _alternating(store, "auto")
    explained = plan.explain(format="json")
    found = explained["optimized"]["device"]["found"]
    gpu, kernel_note = _auto_gpu(found)
    nodes = [(node["name"], node) for node in explained["optimized"]["nodes"]]
    assert [name for name, _ in nodes] == [
        "NORMALIZE_TOTAL",
        "FILTER_CELLS",
        "FUSED_ELEMENTWISE",
        "SCAN",
    ]
    fallback = "auto: no gpu found" if found == "cpu" else "auto: no gpu kernel"
    for name, node in nodes:
        mapped = name in ("NORMALIZE_TOTAL", "FUSED_ELEMENTWISE")
        if mapped and gpu is not None:
            expected = (gpu, "within 1e-6 of cpu", f"cpu->{gpu}->cpu")
        elif mapped:
            expected = ("cpu", kernel_note, None)
        elif name == "SCAN":
            expected = ("cpu", None, None)
        else:
            # Never silent: every compute step on the CPU says why.
            expected = ("cpu", fallback, None)
        assert (node["device"], node["device_note"], node["moves"]) == expected, name
    text = plan.explain()
    filter_line = next(
        line
        for line in text.splitlines()
        if " FILTER_CELLS " in line and "[device" in line
    )
    assert f"[device=cpu ({fallback}) passes=1" in filter_line
    if gpu is not None:
        moved = [line for line in text.splitlines() if f"moves=cpu->{gpu}->cpu" in line]
        assert len(moved) == 2
    # It runs, each step reading the previous one's output through the host.
    results = [
        _alternating(store, device).layer("renorm").to_dense(max_bytes=1_000)
        for device in ("cpu", "auto")
    ]
    assert results[0].shape == (2, 3)
    if gpu is None:
        np.testing.assert_array_equal(results[0], results[1])
    else:
        np.testing.assert_allclose(results[1], results[0], rtol=1e-6, atol=0)


@pytest.mark.parametrize("device", ["cuda", "metal", "wgpu"])
def test_a_named_gpu_without_a_kernel_for_a_step_raises_e501(
    store: Path, device: str
) -> None:
    plan = _alternating(store, device)
    nodes = {
        node["name"]: node for node in plan.explain(format="json")["optimized"]["nodes"]
    }
    note = nodes["FILTER_CELLS"]["device_note"]
    with pytest.raises(cytoplex.DeviceError) as raised:
        plan.layer("renorm").to_dense(max_bytes=1_000)
    if note == "no kernel: CP-E501 when run":
        # The GPU was found: it has the maps' kernels, not the filter's.
        assert nodes["FUSED_ELEMENTWISE"]["device_note"] == "within 1e-6 of cpu"
        assert raised.value.code == "CP-E501"
        assert "'filter_cells'" in str(raised.value)
        assert "device='auto'" in str(raised.value)  # the hint: fall back out loud
    else:
        assert note == "not found: CP-E504 when run"
        assert raised.value.code == "CP-E504"


def _qc(store: Path, device: str) -> _cytoplex.Atlas:
    """QC columns and a filter on a QC metric: GPU kernels since 9.10."""
    return (
        cytoplex.scan(store)
        .with_cells(
            total=cytoplex.qc.total_counts(layer="counts"),
            detected=cytoplex.qc.features_detected(layer="counts"),
            percent=cytoplex.qc.percent_counts_in(
                cytoplex.feature_column("symbol") == "CD4", layer="counts"
            ),
        )
        .filter(cytoplex.qc.total_counts(layer="counts") > 0)
        .on(device=device)  # pyright: ignore[reportArgumentType]
    )


def test_qc_steps_run_on_a_gpu_with_the_cpus_bits(store: Path) -> None:
    explained = _qc(store, "auto").explain(format="json")
    found = explained["optimized"]["device"]["found"]
    gpu, note = _auto_gpu(found)
    expected = (gpu or "cpu", note)
    nodes = {node["name"]: node for node in explained["optimized"]["nodes"]}
    for name in ("WITH_CELLS", "FILTER_CELLS"):
        assert (nodes[name]["device"], nodes[name]["device_note"]) == expected, name
    # On a counts layer a GPU gives the CPU's bits (integer sums).
    cpu, auto = (_qc(store, device).cells.to_polars() for device in ("cpu", "auto"))
    assert_frame_equal(auto, cpu, check_exact=True)
    assert cpu["total"].to_list() == [6.0, 7.0]
