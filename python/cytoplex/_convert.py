"""``cytoplex.convert``: import an AnnData, MuData, 10x or Matrix Market input.

What it does: checks nothing itself; passes the arguments to the Rust importer
(``cytoplex_store::convert``), which streams the input into a new store.

What it does not: read the store back (that is ``cytoplex.scan``, task 7.x).
"""

import os
from collections.abc import Mapping
from typing import Literal

from cytoplex import _cytoplex


def convert(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    layer: str | None = None,
    raw_layer: str | None = None,
    on_duplicate_ids: Literal["error", "suffix"] = "error",
    symbol: str | None = None,
    modalities: Mapping[str, str] | None = None,
    layout: Literal["file", "folder"] = "file",
    overwrite: bool = False,
) -> None:
    """Import a single-cell matrix file into a new cytoplex store.

    The matrix is streamed one cell block at a time; nothing exists at ``target``
    unless the whole import succeeds. Values equal what ``anndata.read_h5ad``,
    ``scanpy.read_10x_h5(gex_only=False)`` and
    ``scanpy.read_10x_mtx(var_names="gene_ids", gex_only=False)`` read, with the
    differences listed in ``deviations.md``: every feature is kept, features are keyed by
    their ID (symbols go to the ``symbol`` column; in a 10x probe matrix the ID is the
    probe's, the file's ``gene_id`` goes to ``probe_gene_id``, and its
    ``filtered_barcodes`` becomes a boolean cell column), string columns become
    categoricals, integer and boolean (0 and 1) matrices become ``uint32`` layers and
    float matrices ``float32``. Missing ``obs``/``var`` values become null: categorical
    code ``-1``, masked nullable entries, and ``NaN`` in a float column (anndata has no
    nullable float). A ``NaN`` in a matrix stays a value.

    In an AnnData, a text column named ``cell_id`` in ``obs`` or ``feature_id`` in
    ``var`` holds the IDs, as ``Atlas.to_anndata(var_names="symbol")`` writes them; the index
    does otherwise. An index with a name of its own is then kept as a column.

    The dense arrays of an AnnData's ``obsm`` and ``varm`` become cell and feature
    embeddings, and ``obsp`` becomes graphs, under their own names: ``float32`` values stay so,
    integers and booleans become ``float64``. What a store cannot hold (a table or sparse
    matrix in ``obsm``, a name with other characters than letters, digits, ``_``, ``.`` and
    ``-``, all of ``varp``) is left out, and one ``UserWarning`` names it, once the
    store is written. Of ``uns`` only the tissue images and scale factors in
    ``uns["spatial"]`` are imported (see ``Atlas.image``); what is left of them is named too.

    A MuData file (``.h5mu``) becomes a store with modalities, which
    ``scan(target).modality("rna")`` opens. Each is what ``convert`` gives for that AnnData
    alone, and they stay in the file's order. They may have different cells: cells are matched
    by their index, and a ``cell_id`` column does not replace it. The global ``obs``,
    ``obsm`` and ``obsp`` become the store's shared cell columns, embeddings and graphs, in
    the file's cell order. A global column such as ``rna:n_genes`` belongs to a
    modality: it is moved there, or left out if the modality has it. Where the two differ, the
    modality's stays and the ``UserWarning`` names the other one, as it does anything else of the
    file's global level that a store cannot hold (``uns``, ``varp``, and ``var`` and ``varm``
    unless they repeat what the modalities have).

    Parameters
    ----------
    source : str or os.PathLike[str]
        One of: an ``.h5ad`` file written by anndata >= 0.8 (``X`` dense, CSR or CSC;
        ``layers``, ``obs``/``var`` columns, embeddings and graphs are imported too); the Zarr folder (v2 or v3)
        ``AnnData.write_zarr`` of anndata >= 0.8 writes, read as an ``.h5ad`` file is and
        told by its content, whatever its name; an ``.h5mu`` file written by mudata, told
        by its content too, whose modalities share their cells (``axis=0``); a 10x ``.h5`` file from
        Cell Ranger (v2 or v3); a 10x matrix directory holding ``matrix.mtx``,
        ``barcodes.tsv`` and ``features.tsv`` or ``genes.tsv`` (each optionally
        gzipped), or the ``.mtx`` file in it.
    target : str or os.PathLike[str]
        Path of the new store.
    layer : str or None, default=None
        Layer name of the main matrix (``X``, or the 10x counts). ``None``: the name
        ``sink_h5ad`` or ``to_anndata`` recorded for ``X`` in an AnnData, else
        ``"counts"``. The record is of the export: after changing ``X``, name what it holds
        now. ``.h5ad`` layers keep their own names. In an ``.h5mu`` file it names the ``X`` of
        every modality.
    raw_layer : str or None, default=None
        For an ``.h5ad`` or ``.h5mu`` file or AnnData ``.zarr`` folder only: layer name of ``raw.X``,
        in an ``.h5mu`` file of each modality that has a ``raw``.
        Files with a normalized ``X``,
        such as CELLxGENE's, keep the counts there: ``layer="lognorm",
        raw_layer="counts"``. ``raw`` must have the features of ``X`` in the same order.
        ``None``: ``raw`` is not imported.
    on_duplicate_ids : {"error", "suffix"}, default="error"
        Repeated cell or feature IDs: ``"error"`` refuses the input before any matrix is
        read; ``"suffix"`` appends ``-1``, ``-2``, ... to later occurrences, as
        ``AnnData.obs_names_make_unique`` does. In an ``.h5mu`` file the cell IDs are those of
        the global ``obs``, so a cell has one ID in all modalities; feature IDs count within one
        modality.
    symbol : str or None, default=None
        The feature column (``var``) that holds the gene symbols, such as
        ``"feature_name"`` in CELLxGENE files. A copy of it is stored as the ``symbol``
        column, which ``by="symbol"`` reads. ``None``: the input's own ``symbol`` column, if
        any (10x inputs have one). In an ``.h5mu`` file it is used in each modality that has the
        column, and at least one must.
    modalities : Mapping[str, str] or None, default=None
        For a 10x ``.h5`` file or matrix directory only: split it by feature type into a store
        with modalities, such as ``{"rna": "Gene Expression", "protein": "Antibody Capture"}``.
        Each key names a modality, which ``scan(target).modality("rna")`` opens, and each value
        is its feature type as the file writes it (the ``feature_type`` column). Every feature
        type of the file must be given, once, so nothing is dropped unseen. ``None``: one
        matrix of all features. An ``.h5mu`` file names its modalities itself.

        All modalities have all cells of the file, in its order, and the whole cell table. The
        other options hold for each of them: ``layer`` names the matrix in every modality,
        ``symbol`` is looked up in each feature table, and repeated feature IDs
        (``on_duplicate_ids``) count within one modality, so two modalities may share an ID.
        ``layout`` and ``overwrite`` are about the whole store.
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
        ``CP-E101``: repeated IDs with ``on_duplicate_ids="error"``.
    InputFileError
        ``CP-E120``: an unknown kind of file or folder, encoding,
        dtype or Zarr codec, or a ``raw_layer`` for an
        input without ``raw`` or whose ``raw`` has other features than ``X``, a MuData in a
        ``.zarr`` folder, with ``axis`` 1 or -1 or within another one, or ``modalities``
        for an input that is not 10x output, has no feature types or only one, or holds a type
        that ``modalities`` does not name; ``CP-E121``: invalid
        input values or structure, such as a negative count in an integer matrix, or a cell of
        a modality that the global ``obs`` of an ``.h5mu`` file lacks.
    StoreInputError
        ``CP-E102``/``CP-E103`` for a bad layer name (an ``.h5ad`` that already has a
        layer with the name of ``X``, such as ``counts``, needs another ``layer``, such as
        ``layer="X"``), ``CP-E104`` for a bad
        ``on_duplicate_ids`` or ``layout``, or for ``modalities`` that are empty, give one
        feature type twice or name one the file lacks (``CP-E102``/``CP-E103`` for the names
        of modalities, too, which may not differ only in case), ``CP-E111``/``CP-E112`` for null IDs or bad columns (a
        ``symbol`` that is missing, not text, or beside a ``symbol`` column too),
        ``CP-E118`` if ``target`` exists and may not be replaced, or lies in the ``.zarr``
        folder read.
    StoreIOError
        ``CP-E110``: ``source`` is missing or unreadable, or the store cannot be written.

    Notes
    -----
    Memory: the cell and feature tables, one cell block per layer and, for matrices not
    stored by cell (CSC ``X``, Matrix Market), up to 256 MiB of entries per layer;
    such inputs are read ``1 + entries / 256 MiB`` times instead of being loaded whole.
    Dense ``X`` is read in slabs of at most 256 MiB. Embeddings and graphs are held whole,
    one at a time. The chunks of a ``.zarr`` folder are
    decoded whole, some at a time. ``modalities`` reads the input as often as without, and holds
    a second copy of part of one cell block, and unwritten entries for each modality. The modalities
    of an ``.h5mu`` file are imported one after another, so it takes about what the largest one does as an
    ``.h5ad`` file, and the cell and feature tables of them all.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import cytoplex as cp
    >>> folder = Path(tempfile.mkdtemp())
    >>> _ = (folder / "matrix.mtx").write_text(
    ...     "%%MatrixMarket matrix coordinate integer general\\n3 2 3\\n"
    ...     "1 1 5\\n3 1 1\\n2 2 7\\n"
    ... )
    >>> _ = (folder / "barcodes.tsv").write_text("AAAC-1\\nAAAG-1\\n")
    >>> _ = (folder / "features.tsv").write_text(
    ...     "ENSG01\\tCD3E\\tGene Expression\\nENSG02\\tCD4\\tGene Expression\\n"
    ...     "ENSG03\\tMS4A1\\tGene Expression\\n"
    ... )
    >>> cp.convert(folder, folder / "pbmc.cpx")
    >>> atlas = cp.scan(folder / "pbmc.cpx")
    >>> atlas.shape, atlas.layers
    ((2, 3), ['counts'])

    With proteins in the file, one modality for each feature type:

    >>> _ = (folder / "features.tsv").write_text(
    ...     "ENSG01\\tCD3E\\tGene Expression\\nENSG02\\tCD4\\tGene Expression\\n"
    ...     "CD3\\tCD3_TotalSeqB\\tAntibody Capture\\n"
    ... )
    >>> kinds = {"rna": "Gene Expression", "protein": "Antibody Capture"}
    >>> cp.convert(folder, folder / "cite.cpx", modalities=kinds)
    >>> cite = cp.scan(folder / "cite.cpx")
    >>> cite.modalities, cite.modality("rna").shape, cite.modality("protein").shape
    (['rna', 'protein'], (2, 2), (2, 1))

    A MuData file has its modalities already: ``cp.convert("cite.h5mu", "cite.cpx")``.
    """
    _cytoplex.convert(
        os.fspath(source),
        os.fspath(target),
        layer=layer,
        raw_layer=raw_layer,
        on_duplicate_ids=on_duplicate_ids,
        symbol=symbol,
        modalities=None if modalities is None else list(modalities.items()),
        layout=layout,
        overwrite=overwrite,
    )
