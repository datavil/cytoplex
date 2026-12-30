"""Hand-written part of the `cytoplex._cytoplex` stub (task 7.6).

`scripts/stubs.py` merges it into the stub that `pyo3-stub-gen` generates from the
bindings, because `pyo3-stub-gen` cannot express it: the generic expression classes
(`CellExpr[Boolean]`, methods typed on `self`, overloads per dtype kind), their
`TypeVar`s and aliases, and the `TypedDict`s that type the dicts `schema()`,
`explain()` and `estimate()` return. `tests/test_stubs.py` checks it against the
extension at run time (names, signatures and docstrings).
"""

import builtins
import collections.abc
from typing import (
    ClassVar,
    Generic,
    Literal,
    NoReturn,
    NotRequired,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    final,
    overload,
)

# For the generated part (`Atlas.pl`).
from cytoplex._plots import Plots  # noqa: F401  # pyright: ignore[reportUnusedImport]
from cytoplex.dtypes import Boolean, ExprDtype, Numeric, String, Unknown

class ColumnLineage(TypedDict):
    """The ``lineage`` of a stored derived column (format.md section 8)."""

    layer: str
    node: str

class ColumnSchema(TypedDict):
    """One ``columns`` entry of ``schema.json`` (format.md section 8)."""

    name: str
    dtype: Literal[
        "Boolean",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "Float32",
        "Float64",
        "String",
        "Enum",
    ]
    n_categories: NotRequired[int]
    ordered: NotRequired[bool]
    lineage: NotRequired[ColumnLineage]

class TableSchema(TypedDict):
    """The ``cells`` or ``features`` entry of ``schema.json``."""

    columns: list[ColumnSchema]

class LayerSchema(TypedDict):
    """One ``layers`` entry of ``schema.json``."""

    name: str
    dtype: Literal["float32", "uint32"]
    nnz: int

class EmbeddingSchema(TypedDict):
    """One ``embeddings`` entry of ``schema.json``."""

    name: str
    axis: Literal["cells", "features"]
    width: int
    dtype: Literal["float32", "float64"]

class GraphSchema(TypedDict):
    """One ``graphs`` entry of ``schema.json``."""

    name: str
    axis: Literal["cells", "features"]
    dtype: Literal["float32", "float64"]
    nnz: int

class ModalitySchema(TypedDict):
    """One ``modalities`` entry of ``schema.json``."""

    name: str
    same_cells: bool

class TilingSchema(TypedDict):
    """The ``tiling`` entry of ``schema.json``: the tile sizes of every layer."""

    cell_block_size: int
    feature_block_size: int

class ImageSchema(TypedDict):
    """One tissue image of an ``ImageLibrarySchema``: ``shape`` is rows, columns and, if it has
    a channel axis, channels."""

    name: str
    shape: list[int]
    dtype: Literal["uint8", "float32"]

class ImageLibrarySchema(TypedDict):
    """One image library, that is one tissue section, of an ``AtlasSchema``."""

    name: str
    images: list[ImageSchema]

class AtlasSchema(TypedDict):
    """What ``Atlas.schema()`` returns: a plan's output schema, shaped like
    ``schema.json``; a size is ``None`` if not known without running the plan."""

    n_cells: int | None
    n_features: int | None
    tiling: TilingSchema
    default_layer: str | None
    cells: TableSchema
    features: TableSchema
    layers: list[LayerSchema]
    embeddings: list[EmbeddingSchema]
    graphs: list[GraphSchema]
    images: list[ImageLibrarySchema]
    modalities: list[ModalitySchema]

class CostEstimate(TypedDict):
    """What running a plan would cost (``Atlas.estimate()``); sizes in bytes."""

    passes: int
    bytes_read: int
    peak_memory: int
    held_memory: int
    result_memory: int
    passes_saved: int
    device: Literal["cpu", "auto", "cuda", "wgpu", "metal"]

class ExplainedStep(TypedDict):
    """One logical step of ``Atlas.explain(format="json")``."""

    id: int
    name: str
    parameters: str
    input: int | None
    note: str | None

class ExplainedOutput(TypedDict):
    """What a terminal reads from the optimized plan (``Atlas.explain``)."""

    node: int
    reads: list[str]

class ExplainedNode(TypedDict):
    """One optimized node of ``Atlas.explain(format="json")`` and how it runs."""

    index: int
    name: str
    parameters: str
    reads: list[str] | None
    input: int | None
    origin: list[int]
    device: Literal["cpu", "cuda", "metal", "vulkan", "dx12", "wgpu"]
    device_note: str | None
    moves: str | None
    passes: int
    statistics_passes: int
    stops_early: bool
    apply_pass: bool
    blocks: Literal["cells", "in_memory", "none"]
    block_cells: int | None
    holds_input: bool

class ExplainedDevice(TypedDict):
    """The device a plan asks for (``Atlas.on``) and the devices found."""

    requested: Literal["cpu", "auto", "cuda", "wgpu", "metal"]
    found: str

class ExplainedPlan(TypedDict):
    """The optimized plan of ``Atlas.explain(format="json")``."""

    device: ExplainedDevice
    outputs: list[ExplainedOutput]
    nodes: list[ExplainedNode]

class Explanation(TypedDict):
    """What ``Atlas.explain(format="json")`` returns: the logical and optimized trees."""

    logical: list[ExplainedStep]
    optimized: ExplainedPlan

class PlanDiagnostic(TypedDict):
    """One problem ``validate_plan`` found in a plan JSON (type checking only)."""

    code: str
    path: str
    message: str
    hint: str

class Estimate(TypedDict):
    """What a handle's data looks like, from metadata alone; ``None`` if not known."""

    n_rows: int | None
    n_columns: int | None
    nnz: int | None
    dense_bytes: int | None

class _SupportsDLPack(Protocol):  # noqa: PYI046 (used by the generated Atlas.with_embedding)
    """An object that exports its memory through DLPack (a torch tensor on the CPU).

    What ``Atlas.with_embedding`` reads besides a NumPy array (task 6.11), through
    ``numpy.from_dlpack``.
    """

    def __dlpack__(self) -> object: ...

_D_co = TypeVar("_D_co", bound=ExprDtype, covariant=True)
_D = TypeVar("_D", bound=ExprDtype)  # noqa: PYI018 (used by the generated Atlas.resolve)
_P = ParamSpec("_P")  # noqa: PYI018 (used by the generated Atlas.pipe)
_T = TypeVar("_T")  # noqa: PYI018 (used by the generated Atlas.pipe)

@final
class CellExpr(Generic[_D_co]):
    """An expression with one value per cell.

    Built with ``cell_column``, ``cell_embedding`` or a ``cytoplex.qc`` metric, or from a
    ``ColExpr`` combined with one, and combined with operators; it records what to
    compute and reads nothing. The type parameter is the dtype kind (``cytoplex.dtypes``): ``.str`` exists only on ``String``
    (and ``Unknown``) expressions, ``&``, ``|`` and ``~`` only on ``Boolean`` ones,
    arithmetic only on ``Numeric`` ones. Combining it with a ``FeatureExpr`` raises
    ``AxisError`` (``CP-E202``, R5).

    Examples
    --------
    >>> cell_column("n_features") > 200
    cell_column('n_features') > 200
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]

    @property
    def dtype(self) -> type[_D_co]:
        """The dtype kind: a class from ``cytoplex.dtypes``.

        Examples
        --------
         >>> cell_column("total_counts").dtype
         <class 'cytoplex.dtypes.Unknown'>
         >>> (cell_column("total_counts") > 0).dtype
         <class 'cytoplex.dtypes.Boolean'>
        """

    def __class_getitem__(cls, item: object) -> object:
        """Subscripting the class, as in ``ColExpr[Boolean]``, gives a
        ``types.GenericAlias`` for annotations evaluated at run time.
        """

    def __eq__(  # type: ignore[override]
        self,
        other: CellExpr[ExprDtype]
        | ColExpr[ExprDtype]
        | builtins.bool
        | float
        | builtins.str,
        /,
    ) -> CellExpr[Boolean]:
        """Compare with ``==``: a boolean expression.

        Both sides must be of one kind (``CP-E205`` otherwise); type checkers cannot
        check that for ``==`` and ``!=``, they fall back to ``object.__eq__``.
        """

    def __ne__(  # type: ignore[override]
        self,
        other: CellExpr[ExprDtype]
        | ColExpr[ExprDtype]
        | builtins.bool
        | float
        | builtins.str,
        /,
    ) -> CellExpr[Boolean]:
        """Compare with ``!=``: a boolean expression.

        Both sides must be of one kind (``CP-E205`` otherwise); type checkers cannot
        check that for ``==`` and ``!=``, they fall back to ``object.__eq__``.
        """

    @overload
    def __lt__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Boolean]:
        """Compare with ``<``: a boolean expression; both sides of one kind."""

    @overload
    def __lt__(
        self: _CellExprString, other: _CellExprString | _ColExprString | builtins.str, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __le__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Boolean]:
        """Compare with ``<=``: a boolean expression; both sides of one kind."""

    @overload
    def __le__(
        self: _CellExprString, other: _CellExprString | _ColExprString | builtins.str, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Boolean]:
        """Compare with ``>``: a boolean expression; both sides of one kind."""

    @overload
    def __gt__(
        self: _CellExprString, other: _CellExprString | _ColExprString | builtins.str, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Boolean]:
        """Compare with ``>=``: a boolean expression; both sides of one kind."""

    @overload
    def __ge__(
        self: _CellExprString, other: _CellExprString | _ColExprString | builtins.str, /
    ) -> CellExpr[Boolean]: ...
    def __add__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Numeric]:
        """``self + other``."""

    def __radd__(self: _CellExprNumeric, other: float, /) -> CellExpr[Numeric]:
        """``other + self``."""

    def __sub__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Numeric]:
        """``self - other``."""

    def __rsub__(self: _CellExprNumeric, other: float, /) -> CellExpr[Numeric]:
        """``other - self``."""

    def __mul__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Numeric]:
        """``self * other``."""

    def __rmul__(self: _CellExprNumeric, other: float, /) -> CellExpr[Numeric]:
        """``other * self``."""

    def __truediv__(
        self: _CellExprNumeric, other: _CellExprNumeric | _ColExprNumeric | float, /
    ) -> CellExpr[Numeric]:
        """``self / other`` (true division)."""

    def __rtruediv__(self: _CellExprNumeric, other: float, /) -> CellExpr[Numeric]:
        """``other / self`` (true division)."""

    def __and__(
        self: _CellExprBoolean,
        other: _CellExprBoolean | _ColExprBoolean | builtins.bool,
        /,
    ) -> CellExpr[Boolean]:
        """``self & other`` (logical and)."""

    def __rand__(self: _CellExprBoolean, other: builtins.bool, /) -> CellExpr[Boolean]:
        """``other & self`` (logical and)."""

    def __or__(
        self: _CellExprBoolean,
        other: _CellExprBoolean | _ColExprBoolean | builtins.bool,
        /,
    ) -> CellExpr[Boolean]:
        """``self | other`` (logical or)."""

    def __ror__(self: _CellExprBoolean, other: builtins.bool, /) -> CellExpr[Boolean]:
        """``other | self`` (logical or)."""

    def __invert__(self: _CellExprBoolean) -> CellExpr[Boolean]:
        """``~self`` (logical not)."""

    def is_null(self) -> CellExpr[Boolean]:
        """Whether each value is missing (null): a boolean expression.

        Missing metadata is null (R9): a categorical code ``-1``, a masked
        nullable entry or a float ``NaN`` of an imported ``.h5ad``. A ``NaN``
        that cytoplex itself writes stays a value, not null. Matrix values and embeddings are never null (an absent
        sparse value is 0), so on them the result is always ``False``. Comparing
        with ``None`` (``x == None``) raises ``CP-E212``; use this instead.

        Returns
        -------
        The same expression class, of dtype ``Boolean``, never null itself.
        Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E207``: the expression would be too deep.

        Examples
        --------
         >>> cell_column("label").is_null()
         cell_column('label').is_null()
        """

    def is_not_null(self) -> CellExpr[Boolean]:
        """Whether each value is present (not null): a boolean expression.

        The negation of ``is_null()``; see there for what is null (R9).

        Returns
        -------
        The same expression class, of dtype ``Boolean``, never null itself.
        Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E207``: the expression would be too deep.

        Examples
        --------
         >>> cell_column("label").is_not_null()
         cell_column('label').is_not_null()
        """

    def log1p(self: _CellExprNumeric) -> CellExpr[Numeric]:
        """The natural logarithm of one plus each value: a float expression.

        ``numpy.log1p``: ``-1`` gives ``-inf``, a value below ``-1`` gives
        ``NaN``, a missing value stays missing. scanpy's ``log1p_`` QC columns
        are ``qc.total_counts().log1p()`` and the like. A ``Float32`` input
        gives ``Float32``, every other number ``Float64``.

        Returns
        -------
        The same expression class, numeric. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not numeric. ``CP-E207``: the
            expression would be too deep.

        Examples
        --------
         >>> cell_column("total_counts").log1p()
         cell_column('total_counts').log1p()
        """

    def is_in(
        self,
        values: collections.abc.Iterable[builtins.str]
        | collections.abc.Iterable[float],
    ) -> CellExpr[Boolean]:
        """Whether each value is one of ``values``: a boolean expression.

        The same as ``==`` with each value, joined by ``|``: a label the column does
        not have matches no row, and a missing value stays missing, so a filter
        drops it. An empty list matches no row.

        Parameters
        ----------
        values : list of str, or list of bool, int and float
            The values to look for, of the expression's kind. Any iterable but a
            ``str`` works, such as a Polars ``Series``.

        Returns
        -------
        The same expression class, of dtype ``Boolean``. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: ``values`` is not a list, or a value is not of the
            expression's kind (cluster labels are text: ``"1"``, not ``1``) or is
            ``None`` (use ``is_null()``). ``CP-E207``: the expression would be too
            deep.

        Examples
        --------
         >>> cell_column("label").is_in(["1", "2"])
         cell_column('label').is_in(['1', '2'])
        """

    def replace(
        self: _CellExprString,
        mapping: collections.abc.Mapping[builtins.str, builtins.str],
    ) -> CellExpr[String]:
        """This text with some values replaced by others, such as cluster labels by
        the names of cell types.

        A value that is no key of ``mapping`` stays as it is, a missing one stays
        missing, and a key the column does not have changes nothing. Two values
        given one name are merged. Added as a column, the result of a categorical
        column is an unordered categorical whose categories follow the column's: a
        new name stands where the first of its old labels stood.

        Parameters
        ----------
        mapping : dict of str to str
            The new value of each old one.

        Returns
        -------
        The same expression class, of dtype ``String``. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression, or ``mapping``
            is not a dict of str to str. ``CP-E207``: the expression would be too
            deep.

        Examples
        --------
         >>> cell_column("label").replace({"0": "T cell"})
         cell_column('label').replace({'0': 'T cell'})
        """

    def recompute(self) -> CellExpr[_D_co]:
        """This column, computed again from its lineage instead of read as stored.

        A derived column the store computed (one whose ``schema.json`` entry
        records ``lineage``, such as ``n_features``) goes stale once a step such as
        a feature ``filter`` changes its inputs: reading it then raises ``CP-E301``.
        A recomputed read is valid there. Nothing is computed now: the executor
        (task 5.x) computes it when the plan runs.

        Returns
        -------
        The same expression class and dtype. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E213``: the expression is not a plain column read.

        Examples
        --------
        >>> cell_column("n_features").recompute()
        cell_column('n_features').recompute()
        """

    def __bool__(self) -> NoReturn:
        """Always raises ``ExpressionError`` (``CP-E206``): use ``&``, ``|``, ``~``."""

    @property
    def str(self: _CellExprString) -> CellStringNamespace:
        """String functions; only on ``String`` (or ``Unknown``) expressions.

        Examples
        --------
         >>> cell_column("label").str.starts_with("MT-")
         cell_column('label').str.starts_with('MT-')
        """

@final
class CellStringNamespace:
    """String functions of a ``CellExpr`` (``CellExpr.str``).

    Examples
    --------
    >>> cell_column("cell_id").str.ends_with("-1")
    cell_column('cell_id').str.ends_with('-1')
    """

    def starts_with(self, prefix: builtins.str) -> CellExpr[Boolean]:
        """Whether each value starts with ``prefix``.

        Parameters
        ----------
        prefix : str
            The prefix, compared byte for byte (case-sensitive).

        Returns
        -------
         CellExpr[Boolean]
            A new expression. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression.

        Examples
        --------
         >>> cell_column("symbol").str.starts_with("MT-")
         cell_column('symbol').str.starts_with('MT-')
        """

    def ends_with(self, suffix: builtins.str) -> CellExpr[Boolean]:
        """Whether each value ends with ``suffix``.

        Parameters
        ----------
        suffix : str
            The suffix, compared byte for byte (case-sensitive).

        Returns
        -------
         CellExpr[Boolean]
            A new expression. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression.

        Examples
        --------
         >>> cell_column("name").str.ends_with("-1")
         cell_column('name').str.ends_with('-1')
        """

_CellExprBoolean: TypeAlias = CellExpr[Boolean] | CellExpr[Unknown]
_CellExprNumeric: TypeAlias = CellExpr[Numeric] | CellExpr[Unknown]
_CellExprString: TypeAlias = CellExpr[String] | CellExpr[Unknown]

@final
class FeatureExpr(Generic[_D_co]):
    """An expression with one value per feature.

    Built with ``feature_column``, ``feature_embedding`` or a ``cytoplex.qc`` metric, or
    from a ``ColExpr`` combined with one, and combined with operators; it records what to compute and reads nothing. The type
    parameter is the dtype kind (``cytoplex.dtypes``): ``.str`` exists only on
    ``String`` (and ``Unknown``) expressions, ``&``, ``|`` and ``~`` only on ``Boolean``
    ones, arithmetic only on ``Numeric`` ones. Combining it with a ``CellExpr`` raises
    ``AxisError`` (``CP-E202``, R5).

    Examples
    --------
    >>> feature_column("symbol").str.starts_with("MT-")
    feature_column('symbol').str.starts_with('MT-')
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]

    @property
    def dtype(self) -> type[_D_co]:
        """The dtype kind: a class from ``cytoplex.dtypes``.

        Examples
        --------
         >>> feature_column("total_counts").dtype
         <class 'cytoplex.dtypes.Unknown'>
         >>> (feature_column("total_counts") > 0).dtype
         <class 'cytoplex.dtypes.Boolean'>
        """

    def __class_getitem__(cls, item: object) -> object:
        """Subscripting the class, as in ``ColExpr[Boolean]``, gives a
        ``types.GenericAlias`` for annotations evaluated at run time.
        """

    def __eq__(  # type: ignore[override]
        self,
        other: FeatureExpr[ExprDtype]
        | ColExpr[ExprDtype]
        | builtins.bool
        | float
        | builtins.str,
        /,
    ) -> FeatureExpr[Boolean]:
        """Compare with ``==``: a boolean expression.

        Both sides must be of one kind (``CP-E205`` otherwise); type checkers cannot
        check that for ``==`` and ``!=``, they fall back to ``object.__eq__``.
        """

    def __ne__(  # type: ignore[override]
        self,
        other: FeatureExpr[ExprDtype]
        | ColExpr[ExprDtype]
        | builtins.bool
        | float
        | builtins.str,
        /,
    ) -> FeatureExpr[Boolean]:
        """Compare with ``!=``: a boolean expression.

        Both sides must be of one kind (``CP-E205`` otherwise); type checkers cannot
        check that for ``==`` and ``!=``, they fall back to ``object.__eq__``.
        """

    @overload
    def __lt__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Boolean]:
        """Compare with ``<``: a boolean expression; both sides of one kind."""

    @overload
    def __lt__(
        self: _FeatureExprString,
        other: _FeatureExprString | _ColExprString | builtins.str,
        /,
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __le__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Boolean]:
        """Compare with ``<=``: a boolean expression; both sides of one kind."""

    @overload
    def __le__(
        self: _FeatureExprString,
        other: _FeatureExprString | _ColExprString | builtins.str,
        /,
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Boolean]:
        """Compare with ``>``: a boolean expression; both sides of one kind."""

    @overload
    def __gt__(
        self: _FeatureExprString,
        other: _FeatureExprString | _ColExprString | builtins.str,
        /,
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Boolean]:
        """Compare with ``>=``: a boolean expression; both sides of one kind."""

    @overload
    def __ge__(
        self: _FeatureExprString,
        other: _FeatureExprString | _ColExprString | builtins.str,
        /,
    ) -> FeatureExpr[Boolean]: ...
    def __add__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Numeric]:
        """``self + other``."""

    def __radd__(self: _FeatureExprNumeric, other: float, /) -> FeatureExpr[Numeric]:
        """``other + self``."""

    def __sub__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Numeric]:
        """``self - other``."""

    def __rsub__(self: _FeatureExprNumeric, other: float, /) -> FeatureExpr[Numeric]:
        """``other - self``."""

    def __mul__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Numeric]:
        """``self * other``."""

    def __rmul__(self: _FeatureExprNumeric, other: float, /) -> FeatureExpr[Numeric]:
        """``other * self``."""

    def __truediv__(
        self: _FeatureExprNumeric,
        other: _FeatureExprNumeric | _ColExprNumeric | float,
        /,
    ) -> FeatureExpr[Numeric]:
        """``self / other`` (true division)."""

    def __rtruediv__(
        self: _FeatureExprNumeric, other: float, /
    ) -> FeatureExpr[Numeric]:
        """``other / self`` (true division)."""

    def __and__(
        self: _FeatureExprBoolean,
        other: _FeatureExprBoolean | _ColExprBoolean | builtins.bool,
        /,
    ) -> FeatureExpr[Boolean]:
        """``self & other`` (logical and)."""

    def __rand__(
        self: _FeatureExprBoolean, other: builtins.bool, /
    ) -> FeatureExpr[Boolean]:
        """``other & self`` (logical and)."""

    def __or__(
        self: _FeatureExprBoolean,
        other: _FeatureExprBoolean | _ColExprBoolean | builtins.bool,
        /,
    ) -> FeatureExpr[Boolean]:
        """``self | other`` (logical or)."""

    def __ror__(
        self: _FeatureExprBoolean, other: builtins.bool, /
    ) -> FeatureExpr[Boolean]:
        """``other | self`` (logical or)."""

    def __invert__(self: _FeatureExprBoolean) -> FeatureExpr[Boolean]:
        """``~self`` (logical not)."""

    def is_null(self) -> FeatureExpr[Boolean]:
        """Whether each value is missing (null): a boolean expression.

        Missing metadata is null (R9): a categorical code ``-1``, a masked
        nullable entry or a float ``NaN`` of an imported ``.h5ad``. A ``NaN``
        that cytoplex itself writes stays a value, not null. Matrix values and embeddings are never null (an absent
        sparse value is 0), so on them the result is always ``False``. Comparing
        with ``None`` (``x == None``) raises ``CP-E212``; use this instead.

        Returns
        -------
        The same expression class, of dtype ``Boolean``, never null itself.
        Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E207``: the expression would be too deep.

        Examples
        --------
         >>> feature_column("label").is_null()
         feature_column('label').is_null()
        """

    def is_not_null(self) -> FeatureExpr[Boolean]:
        """Whether each value is present (not null): a boolean expression.

        The negation of ``is_null()``; see there for what is null (R9).

        Returns
        -------
        The same expression class, of dtype ``Boolean``, never null itself.
        Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E207``: the expression would be too deep.

        Examples
        --------
         >>> feature_column("label").is_not_null()
         feature_column('label').is_not_null()
        """

    def log1p(self: _FeatureExprNumeric) -> FeatureExpr[Numeric]:
        """The natural logarithm of one plus each value: a float expression.

        ``numpy.log1p``: ``-1`` gives ``-inf``, a value below ``-1`` gives
        ``NaN``, a missing value stays missing. scanpy's ``log1p_`` QC columns
        are ``qc.total_counts().log1p()`` and the like. A ``Float32`` input
        gives ``Float32``, every other number ``Float64``.

        Returns
        -------
        The same expression class, numeric. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not numeric. ``CP-E207``: the
            expression would be too deep.

        Examples
        --------
         >>> feature_column("total_counts").log1p()
         feature_column('total_counts').log1p()
        """

    def is_in(
        self,
        values: collections.abc.Iterable[builtins.str]
        | collections.abc.Iterable[float],
    ) -> FeatureExpr[Boolean]:
        """Whether each value is one of ``values``: a boolean expression.

        The same as ``==`` with each value, joined by ``|``: a label the column does
        not have matches no row, and a missing value stays missing, so a filter
        drops it. An empty list matches no row.

        Parameters
        ----------
        values : list of str, or list of bool, int and float
            The values to look for, of the expression's kind. Any iterable but a
            ``str`` works, such as a Polars ``Series``.

        Returns
        -------
        The same expression class, of dtype ``Boolean``. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: ``values`` is not a list, or a value is not of the
            expression's kind (cluster labels are text: ``"1"``, not ``1``) or is
            ``None`` (use ``is_null()``). ``CP-E207``: the expression would be too
            deep.

        Examples
        --------
         >>> feature_column("label").is_in(["1", "2"])
         feature_column('label').is_in(['1', '2'])
        """

    def replace(
        self: _FeatureExprString,
        mapping: collections.abc.Mapping[builtins.str, builtins.str],
    ) -> FeatureExpr[String]:
        """This text with some values replaced by others, such as cluster labels by
        the names of cell types.

        A value that is no key of ``mapping`` stays as it is, a missing one stays
        missing, and a key the column does not have changes nothing. Two values
        given one name are merged. Added as a column, the result of a categorical
        column is an unordered categorical whose categories follow the column's: a
        new name stands where the first of its old labels stood.

        Parameters
        ----------
        mapping : dict of str to str
            The new value of each old one.

        Returns
        -------
        The same expression class, of dtype ``String``. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression, or ``mapping``
            is not a dict of str to str. ``CP-E207``: the expression would be too
            deep.

        Examples
        --------
         >>> feature_column("label").replace({"0": "T cell"})
         feature_column('label').replace({'0': 'T cell'})
        """

    def recompute(self) -> FeatureExpr[_D_co]:
        """This column, computed again from its lineage instead of read as stored.

        A derived column the store computed (one whose ``schema.json`` entry
        records ``lineage``, such as ``n_features``) goes stale once a step such as
        a feature ``filter`` changes its inputs: reading it then raises ``CP-E301``.
        A recomputed read is valid there. Nothing is computed now: the executor
        (task 5.x) computes it when the plan runs.

        Returns
        -------
        The same expression class and dtype. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E213``: the expression is not a plain column read.

        Examples
        --------
        >>> cell_column("n_features").recompute()
        cell_column('n_features').recompute()
        """

    def __bool__(self) -> NoReturn:
        """Always raises ``ExpressionError`` (``CP-E206``): use ``&``, ``|``, ``~``."""

    @property
    def str(self: _FeatureExprString) -> FeatureStringNamespace:
        """String functions; only on ``String`` (or ``Unknown``) expressions.

        Examples
        --------
         >>> feature_column("label").str.starts_with("MT-")
         feature_column('label').str.starts_with('MT-')
        """

@final
class FeatureStringNamespace:
    """String functions of a ``FeatureExpr`` (``FeatureExpr.str``).

    Examples
    --------
    >>> feature_column("symbol").str.starts_with("MT-")
    feature_column('symbol').str.starts_with('MT-')
    """

    def starts_with(self, prefix: builtins.str) -> FeatureExpr[Boolean]:
        """Whether each value starts with ``prefix``.

        Parameters
        ----------
        prefix : str
            The prefix, compared byte for byte (case-sensitive).

        Returns
        -------
         FeatureExpr[Boolean]
            A new expression. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression.

        Examples
        --------
         >>> feature_column("symbol").str.starts_with("MT-")
         feature_column('symbol').str.starts_with('MT-')
        """

    def ends_with(self, suffix: builtins.str) -> FeatureExpr[Boolean]:
        """Whether each value ends with ``suffix``.

        Parameters
        ----------
        suffix : str
            The suffix, compared byte for byte (case-sensitive).

        Returns
        -------
         FeatureExpr[Boolean]
            A new expression. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression.

        Examples
        --------
         >>> feature_column("name").str.ends_with("-1")
         feature_column('name').str.ends_with('-1')
        """

_FeatureExprBoolean: TypeAlias = FeatureExpr[Boolean] | FeatureExpr[Unknown]
_FeatureExprNumeric: TypeAlias = FeatureExpr[Numeric] | FeatureExpr[Unknown]
_FeatureExprString: TypeAlias = FeatureExpr[String] | FeatureExpr[Unknown]

@final
class ColExpr(Generic[_D_co]):
    """An expression of ``col(...)`` names, whose axis is not known yet.

    Built with ``col`` and combined with operators; it records what to compute and reads
    nothing. The method it is given to fixes whether it has one value per cell or per
    feature: ``with_cells`` reads it on the cells, ``with_features`` on the features, and
    ``filter`` on the axis its names are found on, or on ``axis=``. Combined with a
    ``CellExpr`` or a ``FeatureExpr`` it becomes one. The type parameter is the dtype
    kind (``cytoplex.dtypes``), as in ``CellExpr``.

    Examples
    --------
    >>> col("n_features") > 200
    col('n_features') > 200
    >>> type(col("n_features") > cell_column("n_counts")).__name__
    'CellExpr'
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]

    @property
    def dtype(self) -> type[_D_co]:
        """The dtype kind: a class from ``cytoplex.dtypes``.

        Examples
        --------
         >>> col("total_counts").dtype
         <class 'cytoplex.dtypes.Unknown'>
         >>> (col("total_counts") > 0).dtype
         <class 'cytoplex.dtypes.Boolean'>
        """

    def __class_getitem__(cls, item: object) -> object:
        """Subscripting the class, as in ``ColExpr[Boolean]``, gives a
        ``types.GenericAlias`` for annotations evaluated at run time.
        """

    @overload
    def __eq__(  # type: ignore[override]
        self, other: ColExpr[ExprDtype] | builtins.bool | float | builtins.str, /
    ) -> ColExpr[Boolean]:
        """Compare with ``==``: a boolean expression.

        Both sides must be of one kind (``CP-E205`` otherwise); type checkers cannot
        check that for ``==`` and ``!=``, they fall back to ``object.__eq__``.
        """
    @overload
    def __eq__(self, other: CellExpr[ExprDtype], /) -> CellExpr[Boolean]: ...
    @overload
    def __eq__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, other: FeatureExpr[ExprDtype], /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __ne__(  # type: ignore[override]
        self, other: ColExpr[ExprDtype] | builtins.bool | float | builtins.str, /
    ) -> ColExpr[Boolean]:
        """Compare with ``!=``: a boolean expression.

        Both sides must be of one kind (``CP-E205`` otherwise); type checkers cannot
        check that for ``==`` and ``!=``, they fall back to ``object.__eq__``.
        """
    @overload
    def __ne__(self, other: CellExpr[ExprDtype], /) -> CellExpr[Boolean]: ...
    @overload
    def __ne__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, other: FeatureExpr[ExprDtype], /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __lt__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Boolean]:
        """Compare with ``<``: a boolean expression; both sides of one kind."""
    @overload
    def __lt__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __lt__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __lt__(
        self: _ColExprString, other: _ColExprString | builtins.str, /
    ) -> ColExpr[Boolean]: ...
    @overload
    def __lt__(
        self: _ColExprString, other: _CellExprString, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __lt__(
        self: _ColExprString, other: _FeatureExprString, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __le__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Boolean]:
        """Compare with ``<=``: a boolean expression; both sides of one kind."""
    @overload
    def __le__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __le__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __le__(
        self: _ColExprString, other: _ColExprString | builtins.str, /
    ) -> ColExpr[Boolean]: ...
    @overload
    def __le__(
        self: _ColExprString, other: _CellExprString, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __le__(
        self: _ColExprString, other: _FeatureExprString, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Boolean]:
        """Compare with ``>``: a boolean expression; both sides of one kind."""
    @overload
    def __gt__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _ColExprString, other: _ColExprString | builtins.str, /
    ) -> ColExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _ColExprString, other: _CellExprString, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __gt__(
        self: _ColExprString, other: _FeatureExprString, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Boolean]:
        """Compare with ``>=``: a boolean expression; both sides of one kind."""
    @overload
    def __ge__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _ColExprString, other: _ColExprString | builtins.str, /
    ) -> ColExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _ColExprString, other: _CellExprString, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __ge__(
        self: _ColExprString, other: _FeatureExprString, /
    ) -> FeatureExpr[Boolean]: ...
    @overload
    def __add__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Numeric]:
        """``self + other``."""
    @overload
    def __add__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Numeric]: ...
    @overload
    def __add__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Numeric]: ...
    def __radd__(self: _ColExprNumeric, other: float, /) -> ColExpr[Numeric]:
        """``other + self``."""

    @overload
    def __sub__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Numeric]:
        """``self - other``."""
    @overload
    def __sub__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Numeric]: ...
    @overload
    def __sub__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Numeric]: ...
    def __rsub__(self: _ColExprNumeric, other: float, /) -> ColExpr[Numeric]:
        """``other - self``."""

    @overload
    def __mul__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Numeric]:
        """``self * other``."""
    @overload
    def __mul__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Numeric]: ...
    @overload
    def __mul__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Numeric]: ...
    def __rmul__(self: _ColExprNumeric, other: float, /) -> ColExpr[Numeric]:
        """``other * self``."""

    @overload
    def __truediv__(
        self: _ColExprNumeric, other: _ColExprNumeric | float, /
    ) -> ColExpr[Numeric]:
        """``self / other`` (true division)."""
    @overload
    def __truediv__(
        self: _ColExprNumeric, other: _CellExprNumeric, /
    ) -> CellExpr[Numeric]: ...
    @overload
    def __truediv__(
        self: _ColExprNumeric, other: _FeatureExprNumeric, /
    ) -> FeatureExpr[Numeric]: ...
    def __rtruediv__(self: _ColExprNumeric, other: float, /) -> ColExpr[Numeric]:
        """``other / self`` (true division)."""

    @overload
    def __and__(
        self: _ColExprBoolean, other: _ColExprBoolean | builtins.bool, /
    ) -> ColExpr[Boolean]:
        """``self & other`` (logical and)."""
    @overload
    def __and__(
        self: _ColExprBoolean, other: _CellExprBoolean, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __and__(
        self: _ColExprBoolean, other: _FeatureExprBoolean, /
    ) -> FeatureExpr[Boolean]: ...
    def __rand__(self: _ColExprBoolean, other: builtins.bool, /) -> ColExpr[Boolean]:
        """``other & self`` (logical and)."""

    @overload
    def __or__(
        self: _ColExprBoolean, other: _ColExprBoolean | builtins.bool, /
    ) -> ColExpr[Boolean]:
        """``self | other`` (logical or)."""
    @overload
    def __or__(
        self: _ColExprBoolean, other: _CellExprBoolean, /
    ) -> CellExpr[Boolean]: ...
    @overload
    def __or__(
        self: _ColExprBoolean, other: _FeatureExprBoolean, /
    ) -> FeatureExpr[Boolean]: ...
    def __ror__(self: _ColExprBoolean, other: builtins.bool, /) -> ColExpr[Boolean]:
        """``other | self`` (logical or)."""

    def __invert__(self: _ColExprBoolean) -> ColExpr[Boolean]:
        """``~self`` (logical not)."""

    def is_null(self) -> ColExpr[Boolean]:
        """Whether each value is missing (null): a boolean expression.

        Missing metadata is null (R9): a categorical code ``-1``, a masked
        nullable entry or a float ``NaN`` of an imported ``.h5ad``. A ``NaN``
        that cytoplex itself writes stays a value, not null. Matrix values and embeddings are never null (an absent
        sparse value is 0), so on them the result is always ``False``. Comparing
        with ``None`` (``x == None``) raises ``CP-E212``; use this instead.

        Returns
        -------
        The same expression class, of dtype ``Boolean``, never null itself.
        Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E207``: the expression would be too deep.

        Examples
        --------
         >>> col("label").is_null()
         col('label').is_null()
        """

    def is_not_null(self) -> ColExpr[Boolean]:
        """Whether each value is present (not null): a boolean expression.

        The negation of ``is_null()``; see there for what is null (R9).

        Returns
        -------
        The same expression class, of dtype ``Boolean``, never null itself.
        Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E207``: the expression would be too deep.

        Examples
        --------
         >>> col("label").is_not_null()
         col('label').is_not_null()
        """

    def log1p(self: _ColExprNumeric) -> ColExpr[Numeric]:
        """The natural logarithm of one plus each value: a float expression.

        ``numpy.log1p``: ``-1`` gives ``-inf``, a value below ``-1`` gives
        ``NaN``, a missing value stays missing. scanpy's ``log1p_`` QC columns
        are ``qc.total_counts().log1p()`` and the like. A ``Float32`` input
        gives ``Float32``, every other number ``Float64``.

        Returns
        -------
        The same expression class, numeric. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not numeric. ``CP-E207``: the
            expression would be too deep.

        Examples
        --------
         >>> col("total_counts").log1p()
         col('total_counts').log1p()
        """

    def is_in(
        self,
        values: collections.abc.Iterable[builtins.str]
        | collections.abc.Iterable[float],
    ) -> ColExpr[Boolean]:
        """Whether each value is one of ``values``: a boolean expression.

        The same as ``==`` with each value, joined by ``|``: a label the column does
        not have matches no row, and a missing value stays missing, so a filter
        drops it. An empty list matches no row.

        Parameters
        ----------
        values : list of str, or list of bool, int and float
            The values to look for, of the expression's kind. Any iterable but a
            ``str`` works, such as a Polars ``Series``.

        Returns
        -------
        The same expression class, of dtype ``Boolean``. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: ``values`` is not a list, or a value is not of the
            expression's kind (cluster labels are text: ``"1"``, not ``1``) or is
            ``None`` (use ``is_null()``). ``CP-E207``: the expression would be too
            deep.

        Examples
        --------
         >>> col("label").is_in(["1", "2"])
         col('label').is_in(['1', '2'])
        """

    def replace(
        self: _ColExprString,
        mapping: collections.abc.Mapping[builtins.str, builtins.str],
    ) -> ColExpr[String]:
        """This text with some values replaced by others, such as cluster labels by
        the names of cell types.

        A value that is no key of ``mapping`` stays as it is, a missing one stays
        missing, and a key the column does not have changes nothing. Two values
        given one name are merged. Added as a column, the result of a categorical
        column is an unordered categorical whose categories follow the column's: a
        new name stands where the first of its old labels stood.

        Parameters
        ----------
        mapping : dict of str to str
            The new value of each old one.

        Returns
        -------
        The same expression class, of dtype ``String``. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression, or ``mapping``
            is not a dict of str to str. ``CP-E207``: the expression would be too
            deep.

        Examples
        --------
         >>> col("label").replace({"0": "T cell"})
         col('label').replace({'0': 'T cell'})
        """

    def recompute(self) -> ColExpr[_D_co]:
        """This column, computed again from its lineage instead of read as stored.

        A derived column the store computed (one whose ``schema.json`` entry
        records ``lineage``, such as ``n_features``) goes stale once a step such as
        a feature ``filter`` changes its inputs: reading it then raises ``CP-E301``.
        A recomputed read is valid there. Nothing is computed now: the executor
        (task 5.x) computes it when the plan runs.

        Returns
        -------
        The same expression class and dtype. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E213``: the expression is not a plain column read.

        Examples
        --------
        >>> cell_column("n_features").recompute()
        cell_column('n_features').recompute()
        """

    def __bool__(self) -> NoReturn:
        """Always raises ``ExpressionError`` (``CP-E206``): use ``&``, ``|``, ``~``."""

    @property
    def str(self: _ColExprString) -> ColStringNamespace:
        """String functions; only on ``String`` (or ``Unknown``) expressions.

        Examples
        --------
         >>> col("label").str.starts_with("MT-")
         col('label').str.starts_with('MT-')
        """

@final
class ColStringNamespace:
    """String functions of a ``ColExpr`` (``ColExpr.str``).

    Examples
    --------
    >>> col("symbol").str.starts_with("MT-")
    col('symbol').str.starts_with('MT-')
    """

    def starts_with(self, prefix: builtins.str) -> ColExpr[Boolean]:
        """Whether each value starts with ``prefix``.

        Parameters
        ----------
        prefix : str
            The prefix, compared byte for byte (case-sensitive).

        Returns
        -------
         ColExpr[Boolean]
            A new expression. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression.

        Examples
        --------
         >>> col("symbol").str.starts_with("MT-")
         col('symbol').str.starts_with('MT-')
        """

    def ends_with(self, suffix: builtins.str) -> ColExpr[Boolean]:
        """Whether each value ends with ``suffix``.

        Parameters
        ----------
        suffix : str
            The suffix, compared byte for byte (case-sensitive).

        Returns
        -------
         ColExpr[Boolean]
            A new expression. Nothing is read.

        Raises
        ------
        ExpressionError
            ``CP-E205``: the expression is not a string expression.

        Examples
        --------
         >>> col("name").str.ends_with("-1")
         col('name').str.ends_with('-1')
        """

_ColExprBoolean: TypeAlias = ColExpr[Boolean] | ColExpr[Unknown]
_ColExprNumeric: TypeAlias = ColExpr[Numeric] | ColExpr[Unknown]
_ColExprString: TypeAlias = ColExpr[String] | ColExpr[Unknown]
