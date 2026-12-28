"""cytoplex: lazy, streaming single-cell analysis, written in Rust, used from Python.

The top level holds what task 7.1 lists (``scan``, ``convert``, ``from_json``, the
expression constructors and the exception classes), ``concat`` (2.9) and the plan
JSON checks of task 8.4 (``validate_plan``, ``plan_json_schema``), the short aliases
``cell_col`` and ``feature_col`` of ``cell_column`` and ``feature_column`` (7.11),
``from_anndata``, ``convert`` for an ``AnnData`` in memory (issue 24), ``pack`` and
``unpack``, which turn a store folder into one file and back (issue 75),
``sink_modalities``, which saves several atlases as one store (issue 56),
``over_representation`` and ``gsea``, which test the gene sets of a table of markers (issue
92), and ``Atlas``, the type ``scan`` returns, for annotations and ``isinstance``: it cannot be
constructed directly (issue 20). Everything else lives in a namespace:
``cytoplex.qc`` (QC metric expressions), ``cytoplex.errors`` (the exception classes again),
``cytoplex.dtypes`` (expression dtype markers). ``__version__`` and these namespaces are
module attributes, not in ``__all__``.
"""

from cytoplex import dtypes as dtypes
from cytoplex import errors as errors
from cytoplex import qc as qc
from cytoplex._concat import concat
from cytoplex._convert import convert
from cytoplex._cytoplex import (
    Atlas,
    cell_col,
    cell_column,
    cell_embedding,
    col,
    feature_col,
    feature_column,
    feature_embedding,
    from_anndata,
    from_json,
    gsea,
    over_representation,
    plan_json_schema,
    scan,
    validate_plan,
)
from cytoplex._cytoplex import (
    __version__ as __version__,
)
from cytoplex._pack import pack, unpack
from cytoplex._sink_modalities import sink_modalities
from cytoplex.errors import (
    AxisError,
    CorruptStoreError,
    CytoplexError,
    DeviceError,
    DuplicateIdError,
    ExpressionError,
    FormatVersionError,
    InputFileError,
    LayerDtypeError,
    LineageError,
    MemoryLimitError,
    MissingMemberError,
    NotImplementedYetError,
    PackageVersionError,
    PlanError,
    PlotNotFoundError,
    RemovedFeatureError,
    ResolutionError,
    RunCancelledError,
    StaleColumnError,
    StoreInputError,
    StoreIOError,
)

__all__ = [
    "Atlas",
    "AxisError",
    "CorruptStoreError",
    "CytoplexError",
    "DeviceError",
    "DuplicateIdError",
    "ExpressionError",
    "FormatVersionError",
    "InputFileError",
    "LayerDtypeError",
    "LineageError",
    "MemoryLimitError",
    "MissingMemberError",
    "NotImplementedYetError",
    "PackageVersionError",
    "PlanError",
    "PlotNotFoundError",
    "RemovedFeatureError",
    "ResolutionError",
    "RunCancelledError",
    "StaleColumnError",
    "StoreIOError",
    "StoreInputError",
    "cell_col",
    "cell_column",
    "cell_embedding",
    "col",
    "concat",
    "convert",
    "feature_col",
    "feature_column",
    "feature_embedding",
    "from_anndata",
    "from_json",
    "gsea",
    "over_representation",
    "pack",
    "plan_json_schema",
    "scan",
    "sink_modalities",
    "unpack",
    "validate_plan",
]
