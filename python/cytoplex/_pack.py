"""``cytoplex.pack`` and ``cytoplex.unpack``: a store as one file or as a folder (issue 75).

What it does: checks nothing itself; passes the arguments to Rust (``cytoplex_store::pack``
and ``unpack``), which copy every file of the store with the same bytes.

What it does not: change what the store holds, or upgrade its format.
"""

import os

from cytoplex import _cytoplex


def pack(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    /,
    *,
    overwrite: bool = False,
) -> None:
    """Make one ``.cpx`` file of a ``.cpx`` folder.

    The file is an uncompressed zip of the folder's files, each with the same bytes, and
    ``scan`` reads it as it reads the folder. The folder is kept. Equal folders give equal
    files. Nothing exists at ``target`` until the file is complete.

    Parameters
    ----------
    source : str or os.PathLike[str]
        The store folder. Files whose name starts with a dot (``.DS_Store``) are left out.
    target : str or os.PathLike[str]
        Path of the new file, such as ``"pbmc.cpx"``.
    overwrite : bool, default=False
        Replace an existing cytoplex store at ``target``, a file or a folder, once the new
        one is complete. Anything other than a cytoplex store is never replaced.

    Returns
    -------
    None
        The store is written to ``target``.

    Raises
    ------
    StoreInputError
        ``CP-E104`` if ``source`` is one file already; ``CP-E118`` if ``target`` exists and
        may not be replaced, or is ``source`` or lies inside it.
    CorruptStoreError
        ``CP-E116``: ``source`` is not a cytoplex store.
    FormatVersionError
        ``CP-E115``: a store of a version that is not supported.
    StoreIOError
        ``CP-E110``: the folder cannot be read or the file cannot be written.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import cytoplex as cp
    >>> work = Path(tempfile.mkdtemp())
    >>> _ = (work / "matrix.mtx").write_text(
    ...     "%%MatrixMarket matrix coordinate integer general\\n3 2 3\\n"
    ...     "1 1 5\\n3 1 1\\n2 2 7\\n"
    ... )
    >>> _ = (work / "barcodes.tsv").write_text("AAAC-1\\nAAAG-1\\n")
    >>> _ = (work / "genes.tsv").write_text("g1\\tCD3E\\ng2\\tCD4\\ng3\\tMS4A1\\n")
    >>> cp.convert(work, work / "folder.cpx", layout="folder")
    >>> cp.pack(work / "folder.cpx", work / "pbmc.cpx")
    >>> (work / "pbmc.cpx").is_file(), cp.scan(work / "pbmc.cpx").pull("counts:g1").to_list()
    (True, [5, 0])
    """
    _cytoplex.pack(os.fspath(source), os.fspath(target), overwrite=overwrite)


def unpack(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    /,
    *,
    overwrite: bool = False,
) -> None:
    """Make a ``.cpx`` folder of a ``.cpx`` file.

    Every file of the folder has the bytes it has in ``source``, checked against the
    checksums there, and ``scan`` reads the folder as it reads the file. The file is kept.
    Nothing exists at ``target`` until the folder is complete, and nothing is ever written
    outside it.

    Parameters
    ----------
    source : str or os.PathLike[str]
        The one-file store.
    target : str or os.PathLike[str]
        Path of the new folder, such as ``"pbmc-folder.cpx"``.
    overwrite : bool, default=False
        Replace an existing cytoplex store at ``target``, a file or a folder, once the new
        one is complete. Anything other than a cytoplex store is never replaced.

    Returns
    -------
    None
        The store is written to ``target``.

    Raises
    ------
    StoreInputError
        ``CP-E104`` if ``source`` is a folder already; ``CP-E118`` if ``target`` exists and
        may not be replaced, or is ``source``.
    CorruptStoreError
        ``CP-E116``: ``source`` is not a one-file store, or an entry of it has a name that
        leads out of the folder.
    FormatVersionError
        ``CP-E115``: a store of a version that is not supported.
    StoreIOError
        ``CP-E110``: an entry is damaged, or the file cannot be read or the folder written.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import cytoplex as cp
    >>> work = Path(tempfile.mkdtemp())
    >>> _ = (work / "matrix.mtx").write_text(
    ...     "%%MatrixMarket matrix coordinate integer general\\n3 2 3\\n"
    ...     "1 1 5\\n3 1 1\\n2 2 7\\n"
    ... )
    >>> _ = (work / "barcodes.tsv").write_text("AAAC-1\\nAAAG-1\\n")
    >>> _ = (work / "genes.tsv").write_text("g1\\tCD3E\\ng2\\tCD4\\ng3\\tMS4A1\\n")
    >>> cp.convert(work, work / "pbmc.cpx", layout="file")
    >>> cp.unpack(work / "pbmc.cpx", work / "folder.cpx")
    >>> (work / "folder.cpx" / "cells.parquet").is_file()
    True
    """
    _cytoplex.unpack(os.fspath(source), os.fspath(target), overwrite=overwrite)
