"""``cytoplex.sink_modalities``: save several modalities as one store (issue 56).

What it does: checks nothing itself; passes the atlases and the options to Rust
(``crates/cytoplex-py/src/sink_modalities.rs``), which runs each plan into its modality of the
new store, one after another.

What it does not: compute anything across the modalities; that is the work of the joint level
of the store it writes.
"""

import os
from collections.abc import Callable, Mapping
from typing import Literal

from cytoplex import _cytoplex
from cytoplex._cytoplex import Atlas


def sink_modalities(
    modalities: Mapping[str, Atlas],
    path: str | os.PathLike[str],
    /,
    *,
    cells: Literal["shared", "all"],
    layout: Literal["file", "folder"] = "file",
    overwrite: bool = False,
    memory_limit: str | int | None = None,
    threads: int | None = None,
    progress: Callable[[int, int], object] | None = None,
) -> None:
    """Run several atlases and save them as the modalities of one new store.

    Each atlas is an ordinary plan with its own steps, such as the RNA and the protein counts
    of one CITE-seq experiment after quality control. They run one after another, so the
    peak memory is about that of the largest one. ``scan`` opens the new store, and
    ``Atlas.modality`` gives each modality with the layers, columns, embeddings and graphs that
    ``Atlas.sink_zarr`` would have written for it.

    The joint level of the new store has one row per cell. If the atlases are modalities of one
    store, it keeps that store's joint cell columns, embeddings and graphs, cut to the kept
    cells as ``Atlas.filter`` cuts them, and its cell order. Otherwise it holds the cell IDs
    alone, and a warning names what a store's joint level had. After ``Atlas.aggregate`` the
    cells are groups, which joint data says nothing about, so there is no warning for them.

    Parameters
    ----------
    modalities : Mapping of str to Atlas
        Two or more atlases by the name each gets in the new store, in the store's order. Take
        an atlas out of a store with modalities with ``Atlas.modality``.
    path : str or os.PathLike[str]
        The new store, such as ``"clean.cpx"``.
    cells : {"shared", "all"}
        ``"shared"`` keeps the cells that are in every atlas after its steps, in one order, so
        that row ``i`` is the same cell everywhere. A cell that one atlas filters out is then
        out of all of them. ``"all"`` keeps each atlas's own cells, and the joint level holds
        every cell that at least one of them has. There is no default, as the two give different
        data.
    layout : {"file", "folder"}, default="file"
        ``"file"`` writes one ``.cpx`` file; ``"folder"`` a ``.cpx`` folder with the same
        content, as for ``Atlas.sink_zarr``.
    overwrite : bool, default=False
        Replace a cytoplex store already at ``path`` once the new one is complete. Anything else
        at ``path`` is never replaced, nor a store or file that one of the atlases reads, the
        store it is a modality of included.
    memory_limit : str or int or None, default=None
        The most memory this call may add to the process, such as ``"4GB"``, as for
        ``Atlas.sink_zarr``. It holds for the whole call: the runs' needs are added up, as
        the system may keep what an earlier one freed.
    threads : int or None, default=None
        Threads of each run; ``None`` for one per CPU core. The result does not depend on it.
    progress : callable or None, default=None
        Called as ``progress(done, total)`` on the calling thread, from the start again for
        each run.

    Returns
    -------
    None
        The store is written to ``path``; the atlases are unchanged.

    Raises
    ------
    StoreInputError
        ``CP-E102`` or ``CP-E103``: a bad name, or two that differ in case only. ``CP-E104``: a
        bad ``cells`` or ``layout``. ``CP-E118``: ``path`` exists and ``overwrite`` is false, or
        it may not be replaced. ``CP-E131``: an atlas is the joint level of a store with
        modalities; pass its modalities.
    PlanError
        ``CP-E215``: fewer than two atlases, the same one twice, no cell that is in all of them
        with ``cells="shared"``, or a ``memory_limit``, ``threads`` or ``progress`` that is not
        accepted. ``CP-E216``: an atlas already ends in a sink.
    ExpressionError
        ``CP-E205``: a value of ``modalities`` is not an ``Atlas``.
    MemoryLimitError
        ``CP-E401``: a run does not fit in what is left of ``memory_limit``.
    KeyboardInterrupt
        Ctrl-C while a plan computes; nothing is left at ``path``.

    Warns
    -----
    UserWarning
        The atlases do not all come from one store, and one of their stores has joint data,
        which the new store does not get.

    Notes
    -----
    With ``cells="shared"`` an atlas whose filters depend on the data runs twice: once to find its
    cells, once to write them. One whose cells are in another order than the new store's is
    written to a temporary store first, then to the new one in that order.

    Each modality records its own plan, which ``Atlas.provenance`` rebuilds. The store as a whole
    records none, nor does a modality whose cells were put in another order, since no single plan
    gives them (``CP-E304``).

    Examples
    --------
    >>> import cytoplex as cp
    >>> cite = cp.scan(multimodal_store)
    >>> rna = cite.modality("rna").filter(cp.qc.total_counts(layer="counts") >= 7)
    >>> protein = cite.modality("protein")
    >>> target = multimodal_store.parent / "clean.cpx"
    >>> cp.sink_modalities({"rna": rna, "protein": protein}, target, cells="shared")
    >>> clean = cp.scan(target)
    >>> clean.modalities
    ['rna', 'protein']
    >>> clean.shape, clean.modality("protein").shape
    ((1, 0), (1, 3))
    """
    _cytoplex.sink_modalities(
        list(modalities.items()),
        os.fspath(path),
        cells=cells,
        layout=layout,
        overwrite=overwrite,
        memory_limit=memory_limit,
        threads=threads,
        progress=progress,
    )
