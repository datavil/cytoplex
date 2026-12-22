"""cytoplex: lazy, streaming single-cell analysis, written in Rust, used from Python.

The top level holds what task 7.1 lists (``scan``, ``convert``, ``from_json``, the
expression constructors and the exception classes), ``concat`` (2.9) and the plan
JSON checks of task 8.4 (``validate_plan``, ``plan_json_schema``), the short aliases
``cell_col`` and ``feature_col`` of ``cell_column`` and ``feature_column`` (7.11),
``from_anndata``, ``convert`` for an ``AnnData`` in memory (issue 24), and
``Atlas``, the type ``scan`` returns, for annotations and ``isinstance``: it cannot be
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
    cell_profile,
    feature,
    feature_col,
    feature_column,
    feature_embedding,
    from_anndata,
    from_json,
    gene_expression,
    plan_json_schema,
    scan,
    validate_plan,
)
from cytoplex._cytoplex import (
    __version__ as __version__,
)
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
    PlanError,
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
    "PlanError",
    "RemovedFeatureError",
    "ResolutionError",
    "RunCancelledError",
    "StaleColumnError",
    "StoreIOError",
    "StoreInputError",
    "cell_col",
    "cell_column",
    "cell_embedding",
    "cell_profile",
    "concat",
    "convert",
    "feature",
    "feature_col",
    "feature_column",
    "feature_embedding",
    "from_anndata",
    "from_json",
    "gene_expression",
    "plan_json_schema",
    "scan",
    "validate_plan",
]
