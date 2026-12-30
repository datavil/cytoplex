"""The anndata side of ``Atlas.to_anndata`` (task 7.8) and ``from_anndata`` (issue 24):
an ``.h5ad`` written by cytoplex, read under scanpy's names, and one written for it.

What it does: reads the temporary ``.h5ad`` the terminal wrote (2.7's export of the
plan's output), renames the ``obsm`` keys as the Rust side decided (``pca`` to
``X_pca``) and, if asked, names the features by a text feature column, made unique as
``AnnData.var_names_make_unique`` does. ``write`` writes what ``convert`` imports of an
``AnnData`` to the temporary ``.h5ad`` that ``from_anndata`` converts.

What it does not: run plans, check arguments (the Rust side does, with coded errors),
or import anndata at cytoplex's import (anndata is an optional dependency, ``cytoplex[plot]``).
"""

import re
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import anndata

# anndata and pandas ship without complete type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
# pyright: reportAttributeAccessIssue=false


#: The ``uns`` entry with the layer name of ``X`` (``X_LAYER_KEY`` of cytoplex-store).
X_LAYER_KEY = "cytoplex_x_layer"


def read(
    path: str, obsm_keys: dict[str, str], var_names: str | None
) -> "anndata.AnnData":
    """Read the ``.h5ad`` at ``path`` into memory under scanpy's names.

    Parameters
    ----------
    path : str
        The ``.h5ad`` file cytoplex wrote.
    obsm_keys : dict of str to str
        The new ``obsm`` key of each cell embedding (``{"pca": "X_pca"}``).
    var_names : str or None
        A text feature column to name the features by; ``None`` keeps the feature IDs.

    Returns
    -------
    anndata.AnnData
        A new object read from the file (the file can be deleted afterwards).

    Examples
    --------
    >>> import anndata, numpy as np, pandas as pd, tempfile
    >>> from pathlib import Path
    >>> var = pd.DataFrame(
    ...     {"symbol": ["A", "A", None]},
    ...     index=pd.Index(["G1", "G2", "G3"], name="feature_id"),
    ... )
    >>> source = anndata.AnnData(np.zeros((1, 3), np.float32), var=var)
    >>> source.obsm["pca"] = np.zeros((1, 2), np.float32)
    >>> path = Path(tempfile.mkdtemp()) / "x.h5ad"
    >>> source.write_h5ad(path)
    >>> adata = read(str(path), {"pca": "X_pca"}, "symbol")
    >>> list(adata.var_names), list(adata.obsm)
    (['A', 'A-1', 'G3'], ['X_pca'])
    """
    import anndata
    import pandas as pd

    adata = anndata.read_h5ad(path)
    adata.obsm = {obsm_keys.get(key, key): adata.obsm[key] for key in adata.obsm}
    if var_names is not None and var_names != adata.var.index.name:
        feature_ids = adata.var.index.astype(str)
        values = adata.var[var_names]
        labels = [
            feature_id if pd.isna(value) else str(value)
            for feature_id, value in zip(feature_ids, values, strict=True)
        ]
        adata.var.insert(
            0, str(adata.var.index.name or "feature_id"), list(feature_ids)
        )
        # anndata warns on repeated names until they are made unique, just below,
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*not unique", category=UserWarning
            )
            # And on suffixes it picks: cytoplex's docstring states the rule instead.
            warnings.filterwarnings(
                "ignore", message="Suffix used", category=UserWarning
            )
            adata.var_names = labels
            adata.var_names_make_unique()
        adata.var.index.name = None
    return adata


def write(adata: "anndata.AnnData", path: str, *, raw: bool = False) -> list[str]:
    """Write the members of ``adata`` that ``convert`` imports to an ``.h5ad`` file.

    These are ``X``, ``layers``, ``obs`` and ``var``, the numeric arrays of ``obsm`` and
    ``varm``, the numeric matrices of ``obsp``, and of ``uns`` the tissue images in
    ``spatial`` and the name ``Atlas.to_anndata`` recorded for ``X``. They go through a second ``AnnData``
    that shares the matrices, because ``AnnData.write_h5ad`` changes the object it is
    called on: string columns become categoricals, and a view becomes a copy.

    Parameters
    ----------
    adata : anndata.AnnData
        The object to write; it is not changed. One backed by a file, or lazy, is read
        into memory first.
    path : str
        The ``.h5ad`` file to create.
    raw : bool, default=False
        Write ``adata.raw`` too, if there is one (``raw_layer`` of ``from_anndata``).

    Returns
    -------
    list of str
        The other members of ``obsm``, ``varm``, ``obsp``, ``varp`` and
        ``uns["spatial"]``, each with why it was not written, as ``obsm/table (a DataFrame)``.

    Examples
    --------
    >>> import anndata, numpy as np, tempfile
    >>> from pathlib import Path
    >>> adata = anndata.AnnData(np.ones((2, 3), np.float32))
    >>> adata.uns["note"] = "not imported"
    >>> path = Path(tempfile.mkdtemp()) / "x.h5ad"
    >>> write(adata, str(path))
    []
    >>> written = anndata.read_h5ad(path)
    >>> written.shape, list(written.uns)
    ((2, 3), [])
    """
    import anndata
    import pandas as pd

    left_out: list[str] = []
    # The tables of `anndata.experimental.read_lazy` are not pandas frames.
    if adata.isbacked or not isinstance(adata.obs, pd.DataFrame):
        adata = adata.to_memory()
    with warnings.catch_warnings():
        # Repeated names are for ``on_duplicate_ids`` to refuse or to make unique.
        warnings.filterwarnings("ignore", message=".*not unique", category=UserWarning)
        shared = anndata.AnnData(
            X=adata.X,
            obs=cast(pd.DataFrame, adata.obs).copy(),
            var=cast(pd.DataFrame, adata.var).copy(),
            # anndata 0.13 lists X among the layers, under None.
            layers={
                name: matrix
                for name, matrix in adata.layers.items()
                if name is not None
            },
            obsm=_numeric(adata.obsm, "obsm", left_out),
            varm=_numeric(adata.varm, "varm", left_out),
            obsp=_numeric(adata.obsp, "obsp", left_out),
        )
        left_out += [
            f"varp/{name} (graphs of features are not stored)" for name in adata.varp
        ]
        # None without a raw, which anndata's annotation leaves out.
        raw_part = cast("anndata.Raw | None", adata.raw) if raw else None
        if raw_part is not None:
            shared.raw = anndata.AnnData(X=raw_part.X, var=raw_part.var.copy())
        # The layer name `Atlas.to_anndata` recorded for `X`; Rust ignores a bad one, but
        # HDF5 cannot hold every string.
        name = adata.uns.get(X_LAYER_KEY)
        if isinstance(name, str) and name.isprintable():
            shared.uns[X_LAYER_KEY] = str(name)
        spatial = _spatial(adata.uns.get("spatial"), left_out)
        if spatial:
            shared.uns["spatial"] = spatial
    shared.write_h5ad(path)
    return left_out


def _spatial(spatial: Any, left_out: list[str]) -> dict[str, Any]:
    """The images and scale factors of ``uns["spatial"]`` to write, by library.

    The importer checks what is written once more; here goes what HDF5 cannot hold.

    Parameters
    ----------
    spatial : Any
        ``adata.uns["spatial"]``, or ``None`` without one.
    left_out : list of str
        Gets one entry for each member that is not written.

    Returns
    -------
    dict of str to Any
        ``{library: {"images": {...}, "scalefactors": {...}}}``, the arrays not copied.

    Examples
    --------
    >>> import numpy as np
    >>> library = {"images": {"hires": np.zeros((2, 2, 3))}, "metadata": {"a": 1}}
    >>> left_out = []
    >>> kept = _spatial({"V1": library}, left_out)
    >>> kept["V1"]["images"]["hires"].shape
    (2, 2, 3)
    >>> left_out
    ['uns/spatial/V1/metadata (only images and scale factors are stored)']
    """
    kept: dict[str, Any] = {}
    if spatial is None:
        return kept
    if not isinstance(spatial, Mapping):
        left_out.append("uns/spatial (it is not a dictionary of libraries)")
        return kept
    for name, library in spatial.items():
        place = f"uns/spatial/{name}"
        if not isinstance(library, Mapping):
            left_out.append(f"{place} (it is not an image library)")
        elif not _can_be_key(name):
            left_out.append(f"{place} (HDF5 cannot hold the name)")
        else:
            kept[name] = _library(library, place, left_out)
    return kept


def _library(
    library: Mapping[Any, Any], place: str, left_out: list[str]
) -> dict[str, dict[str, Any]]:
    """The images and scale factors of one library to write.

    Parameters
    ----------
    library : Mapping
        ``adata.uns["spatial"][name]``.
    place : str
        Its path, for ``left_out``.
    left_out : list of str
        Gets one entry for each member that is not written.

    Returns
    -------
    dict of str to dict
        ``images`` and ``scalefactors``, each maybe empty.

    Examples
    --------
    >>> left_out = []
    >>> _library({"scalefactors": {"a": 0.5, "b": "x"}}, "uns/spatial/V1", left_out)
    {'images': {}, 'scalefactors': {'a': 0.5}}
    >>> left_out
    ['uns/spatial/V1/scalefactors/b (a str)']
    """
    kept: dict[str, dict[str, Any]] = {"images": {}, "scalefactors": {}}
    for part, members in library.items():
        if part not in kept or not isinstance(members, Mapping):
            left_out.append(
                f"{place}/{part} (only images and scale factors are stored)"
            )
            continue
        for key, value in members.items():
            is_number = isinstance(value, (int, float))
            kind = getattr(getattr(value, "dtype", None), "kind", None)
            if not _can_be_key(key):
                why = "HDF5 cannot hold the name"
            elif not is_number and kind is None:
                why = f"a {type(value).__name__}"
            elif not is_number and kind not in tuple("biuf"):
                why = f"its values are {value.dtype}"
            else:
                kept[part][key] = value
                continue
            left_out.append(f"{place}/{part}/{key} ({why})")
    return kept


def _can_be_key(name: Any) -> bool:
    """Whether HDF5 can hold ``name`` as the name of one member.

    Parameters
    ----------
    name : Any
        A key of a dictionary of ``uns``.

    Returns
    -------
    bool
        ``False`` for what is no text, is empty, or would be a path.

    Examples
    --------
    >>> _can_be_key("Slice 1 (left)"), _can_be_key("a/b"), _can_be_key(".")
    (True, False, False)
    """
    if not isinstance(name, str) or name in ("", ".", ".."):
        return False
    return "/" not in name and name.isprintable()


def _numeric(
    members: Mapping[Any, Any], group: str, left_out: list[str]
) -> dict[str, Any]:
    """The members of ``obsm``, ``varm`` or ``obsp`` to write; the others go to ``left_out``.

    Written are arrays of numbers, and in ``obsp`` sparse matrices too, whose names HDF5 can
    hold. The importer checks what is written once more.

    Parameters
    ----------
    members : Mapping
        ``adata.obsm``, ``adata.varm`` or ``adata.obsp``.
    group : str
        Its name.
    left_out : list of str
        Gets one entry for each member that is not written.

    Returns
    -------
    dict of str to Any
        The members to write, not copied.

    Examples
    --------
    >>> import numpy as np
    >>> left_out = []
    >>> list(_numeric({"X_pca": np.ones((2, 2)), "a b": 1}, "obsm", left_out))
    ['X_pca']
    >>> left_out
    ["obsm/a b (not a valid name: A-Z, a-z, 0-9, '_', '-' and, not first, '.')"]
    """
    from scipy import sparse

    kept: dict[str, Any] = {}
    for name, value in members.items():
        is_sparse = sparse.issparse(value)
        kind = getattr(getattr(value, "dtype", None), "kind", None)
        if not re.fullmatch(r"(?!\.)[A-Za-z0-9_.-]+", str(name)):
            why = "not a valid name: A-Z, a-z, 0-9, '_', '-' and, not first, '.'"
        elif kind is None or (is_sparse and group != "obsp"):
            why = f"a {type(value).__name__}"
        elif kind not in "biuf":
            why = f"its values are {value.dtype}"
        else:
            # anndata writes no other sparse formats.
            compressed = not is_sparse or value.format in ("csr", "csc")
            kept[str(name)] = value if compressed else value.tocsr()
            continue
        left_out.append(f"{group}/{name} ({why})")
    return kept
