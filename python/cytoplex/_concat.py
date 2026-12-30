"""``cytoplex.concat``: combine several samples into one store (task 2.9).

What it does: checks nothing itself; passes the arguments to the Rust writer
(``cytoplex_store::concat``), which streams every source into a new store.

What it does not: build a lazy plan over several stores; the combined store is
written once.
"""

import os
from collections.abc import Sequence
from typing import Literal

from cytoplex import _cytoplex


def concat(
    sources: Sequence[str | os.PathLike[str]],
    target: str | os.PathLike[str],
    *,
    label: str = "sample",
    keys: Sequence[str] | None = None,
    join: Literal["inner", "outer"] = "inner",
    layer: str | None = None,
    on_duplicate_ids: Literal["error", "suffix"] = "error",
    symbol: str | None = None,
    layout: Literal["file", "folder"] = "file",
    overwrite: bool = False,
) -> None:
    """Combine several samples into a new cytoplex store, as ``anndata.concat``.

    The cells of every source are written one after the other, in source order, one
    cell block at a time; nothing exists at ``target`` unless the whole write succeeds.
    The result equals ``anndata.concat(adatas, label=label, keys=keys, join=join,
    merge="same")`` on the sources read by anndata, with the differences listed in
    ``deviations.md``: feature columns equal in every source are kept (anndata's default
    ``merge=None`` keeps none), integer cell columns missing in a source hold nulls
    (anndata casts them to float with ``NaN``), and the importer's own differences
    (see ``cytoplex.convert``). The new store records a default layer only if every source
    records that same layer (a store, or an ``.h5ad`` cytoplex wrote).

    Stores with modalities are joined modality by modality, each as it would be alone, and so
    are their shared cell columns. All sources must then have the same modalities, matched by
    name; the new store has them in the first source's order. ``label`` is added to the shared
    cells and to every modality.

    Parameters
    ----------
    sources : Sequence of str or os.PathLike[str]
        The samples: cytoplex stores, or any input ``cytoplex.convert`` reads (``.h5ad``, ``.zarr``,
        10x ``.h5``, a 10x matrix directory or its ``.mtx`` file), mixed freely.
    target : str or os.PathLike[str]
        Path of the new store. It may not be a source.
    label : str, default="sample"
        Name of the cell column naming each cell's source, an Enum whose categories
        are ``keys`` in order. A column of that name in the sources is replaced.
    keys : Sequence of str or None, default=None
        The label of each source, one per source, all different. ``None`` takes the
        source names: the file or directory name without ``.h5ad``, ``.h5``,
        ``.mtx``, ``.mtx.gz``, ``.cpx`` or ``.zarr``.
    join : {"inner", "outer"}, default="inner"
        Features are matched by ``feature_id``. ``"inner"`` keeps the features of every source,
        in the first source's order; ``"outer"`` the features of any source, sorted by ID
        unless all sources have the same features in the same order (as pandas). A feature
        a source lacks has no values in its cells (zeros, R9). Layers and cell columns
        are joined the same way: a source without a layer gives no values, a source
        without a cell column nulls.
    layer : str or None, default=None
        Layer name of an input's main matrix (``X``, or the 10x counts), as in
        ``cytoplex.convert``. ``None``: the name each ``.h5ad`` written by cytoplex records
        for its ``X``, else ``"counts"``. Stores keep their layer names.
    on_duplicate_ids : {"error", "suffix"}, default="error"
        A cell ID in more than one source: ``"error"`` refuses before any matrix is
        read; ``"suffix"`` appends ``-1``, ``-2``, ... to later occurrences, as
        ``AnnData.obs_names_make_unique`` after ``anndata.concat``. Inputs apply it to
        their own repeated IDs too, as ``cytoplex.convert`` does. With modalities the shared
        cells decide: a cell gets one new ID, the same in every modality.
    symbol : str or None, default=None
        The feature column (``var``) that holds the gene symbols, such as
        ``"feature_name"`` in CELLxGENE files. A copy of it is stored as the ``symbol``
        column, which ``by="symbol"`` reads. ``None``: each input's own ``symbol`` column, if
        any. Stores keep their ``symbol`` column.
    layout : {"file", "folder"}, default="file"
        ``"file"`` writes one ``.cpx`` file, which can be copied, sent and uploaded like any
        file; ``"folder"`` a ``.cpx`` folder with the same content. ``scan`` reads both;
        ``pack`` and ``unpack`` turn one into the other.
    overwrite : bool, default=False
        Replace an existing cytoplex store at ``target``, in either layout, once the new one
        is complete.
        Anything other than a cytoplex store is never replaced.

    Returns
    -------
    None
        The store is written to ``target``; nothing is returned or kept in memory.

    Raises
    ------
    DuplicateIdError
        ``CP-E101``: a cell ID in more than one source with
        ``on_duplicate_ids="error"``.
    StoreInputError
        ``CP-E104`` for no sources, sources with layers but no layer name in common
        (``join="inner"``), a ``keys`` of another length, repeated keys (or
        sources with the same name and no ``keys``), a ``label`` of ``"cell_id"``, or
        a bad ``join``/``on_duplicate_ids``/``layout``, stores with different modalities, or
        ``keys`` that give two image libraries the same name, or ``label="library_id"`` with
        a source that has several;
        ``CP-E131`` for a store with modalities beside a source with one matrix; ``CP-E112`` for a cell column whose
        dtypes cannot be combined (text or booleans in one source, numbers in
        another), or an input's ``symbol`` column that ``cytoplex.convert`` refuses;
        ``CP-E118`` if ``target`` exists and may not be replaced, or is a source.
    InputFileError
        ``CP-E120``/``CP-E121`` for an input ``cytoplex.convert`` refuses, and ``CP-E120`` for
        a MuData ``.h5mu`` file: convert it first.
    StoreIOError
        ``CP-E110``: a source is missing or unreadable, or the store cannot be
        written.

    Notes
    -----
    Memory: the cell and feature tables of every source and of the result, and one
    cell block per layer of the source being read (plus an input's own buffers, as
    in ``cytoplex.convert``). Modalities are written one after another, so their matrices do
    not add up, but their tables do. ``uint32`` and ``float32`` layers of the same name give a
    ``float32`` layer. Embeddings and graphs of the sources, joint ones too, are not carried
    over.

    Tissue images of all sources are copied. A library, that is a tissue section, whose name
    several sources have is renamed ``<library>-<key>`` in each (``/`` in a key becomes ``_``),
    and the cell column ``library_id`` names the library each cell lies on: it is filled in
    for a source with one library, and renamed with it otherwise. With
    ``label="library_id"`` each source's library takes its key as name.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import cytoplex as cp
    >>> folder = Path(tempfile.mkdtemp())
    >>> for name, features in [("a", "ENSG01\\tCD3E\\nENSG02\\tCD4\\n"), ("b", "ENSG02\\tCD4\\n")]:
    ...     sample = folder / name
    ...     sample.mkdir()
    ...     n_features = features.count("\\n")
    ...     _ = (sample / "matrix.mtx").write_text(
    ...         "%%MatrixMarket matrix coordinate integer general\\n"
    ...         f"{n_features} 1 1\\n{n_features} 1 7\\n"
    ...     )
    ...     _ = (sample / "barcodes.tsv").write_text(f"{name}-AAAC-1\\n")
    ...     _ = (sample / "genes.tsv").write_text(features)
    >>> cp.concat([folder / "a", folder / "b"], folder / "both.cpx", join="outer")
    >>> both = cp.scan(folder / "both.cpx")
    >>> both.shape
    (2, 2)
    >>> both.cells.to_polars()["sample"].to_list()
    ['a', 'b']
    """
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]  # one path, not one per character
    _cytoplex.concat(
        [os.fspath(source) for source in sources],
        os.fspath(target),
        label=label,
        # A bare string is one key, not one per character.
        keys=None if keys is None else [keys] if isinstance(keys, str) else list(keys),
        join=join,
        layer=layer,
        on_duplicate_ids=on_duplicate_ids,
        symbol=symbol,
        layout=layout,
        overwrite=overwrite,
    )
