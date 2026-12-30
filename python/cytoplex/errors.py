"""cytoplex exception classes (task 8.1, R10).

GENERATED from errors.toml by scripts/error_registry.py. Do not edit.

Every cytoplex error has a stable ``CP-Exxx`` code, a message, a fix hint and a docs
link. Each class subclasses `CytoplexError` and the matching builtin, so for example
``except ValueError`` also catches a `ResolutionError`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, NamedTuple, TypeAlias, cast

__all__ = [
    "AxisError",
    "CorruptStoreError",
    "CytoplexError",
    "DeviceError",
    "DuplicateIdError",
    "ExpressionError",
    "FieldValue",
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
]

FieldValue: TypeAlias = str | int | tuple[str, ...]
"""The type of an error field value (`list[str]` fields are stored as tuples)."""


class _Field(NamedTuple):
    name: str
    type: Literal["str", "int", "list[str]", "suggestions"]


class _Entry(NamedTuple):
    class_name: str
    message: str
    hint: str
    docs_url: str
    fields: tuple[_Field, ...]


def _check(code: str, field: _Field, value: object) -> FieldValue:
    """Return `value` as stored, or raise TypeError if it has the wrong type."""
    if field.type == "str" and isinstance(value, str):
        return value
    if field.type == "int" and type(value) is int and 0 <= value < 2**64:
        return value
    if (
        field.type in ("list[str]", "suggestions")
        and isinstance(value, Sequence)
        and not isinstance(value, str)
    ):
        items = tuple(cast("Sequence[object]", value))
        if all(isinstance(item, str) for item in items):
            return tuple(str(item) for item in items)
    raise TypeError(f"{code}: field '{field.name}' must be {field.type}")


def _text(field: _Field, value: FieldValue) -> str:
    """One field as a template shows it (the same as Rust).

    Lists render as 'a', 'b' (a ... after other items, the mark of a shortened
    list, without quotes); suggestions as "; did you mean 'a', 'b'?", or as
    nothing when there are none.
    """
    if not isinstance(value, tuple):
        return str(value)
    shortened = len(value) > 1 and value[-1] == "..."
    quoted = [f"'{item}'" for item in (value[:-1] if shortened else value)]
    items = ", ".join([*quoted, "..."] if shortened else quoted)
    if field.type != "suggestions":
        return items
    return f"; did you mean {items}?" if items else ""


def _render(
    template: str, fields: tuple[_Field, ...], values: Mapping[str, FieldValue]
) -> str:
    """Fill a template with the values of `fields`."""
    text = {field.name: _text(field, values[field.name]) for field in fields}
    return template.format_map(text)


class CytoplexError(Exception):
    """Base class of every cytoplex error.

    Catch it to handle any cytoplex error. Only its subclasses are raised, each with a
    registered ``CP-Exxx`` code.

    Parameters
    ----------
    code : str
        A registered ``CP-Exxx`` code of this class.
    **fields : str | int | Sequence[str]
        The structured fields of that code, by name.

    Attributes
    ----------
    code : str
        The stable ``CP-Exxx`` code.
    message : str
        What was wrong and where, without the code.
    hint : str
        How to fix it.
    docs_url : str
        The link to this code's documentation.
    fields : Mapping[str, FieldValue]
        The structured fields, read-only (`list[str]` values as tuples).

    Raises
    ------
    TypeError
        If the code is not registered for this class, or a field is missing,
        unknown or of the wrong type (a bug in cytoplex, not in the caller's input).

    Examples
    --------
    >>> try:
    ...     raise ResolutionError("CP-E201", name="CD3E", candidates=["log1p:CD3E"])
    ... except CytoplexError as error:
    ...     print(error.code, error.fields["name"])
    CP-E201 CD3E
    """

    code: str
    message: str
    hint: str
    docs_url: str
    fields: Mapping[str, FieldValue]

    def __init__(self, code: str, /, **fields: str | int | Sequence[str]) -> None:
        entry = _REGISTRY.get(code)
        if entry is None or entry.class_name != _class_name(type(self)):
            raise TypeError(f"{code!r} is not a registered {type(self).__name__} code")
        names = [field.name for field in entry.fields]
        if sorted(fields) != sorted(names):
            raise TypeError(f"{code}: expected fields {names}, got {sorted(fields)}")
        values = {
            field.name: _check(code, field, fields[field.name])
            for field in entry.fields
        }
        self.code = code
        self.fields = MappingProxyType(values)
        self.message = _render(entry.message, entry.fields, values)
        self.hint = _render(entry.hint, entry.fields, values)
        self.docs_url = entry.docs_url
        super().__init__(
            f"{code}: {self.message}\nhint: {self.hint}\ndocs: {self.docs_url}"
        )

    def __reduce__(self) -> tuple[object, ...]:
        """Pickle by code and fields, so the error survives a process boundary."""
        return (_rebuild, (type(self), self.code, dict(self.fields)))


def _class_name(cls: type[CytoplexError]) -> str:
    """Return the registered class `cls` is or derives from (user subclasses too)."""
    for parent in cls.__mro__:
        if parent.__module__ == __name__ and parent is not CytoplexError:
            return parent.__name__
    return ""


def _rebuild(
    cls: type[CytoplexError], code: str, fields: dict[str, FieldValue]
) -> CytoplexError:
    return cls(code, **fields)


class DuplicateIdError(CytoplexError, ValueError):
    """Cell or feature IDs that must be unique are not.

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E101``: IDs written to a store are not unique.
    - ``CP-E130``: Two groups of a multi-column aggregate step have one name (their values joined with `_`).

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = DuplicateIdError("CP-E101", axis="features", n_duplicated=12, ids=["ENSG01", "ENSG02"])
    >>> error.code
    'CP-E101'
    >>> isinstance(error, ValueError)
    True
    """


class ResolutionError(CytoplexError, ValueError):
    """A name or symbol does not resolve to exactly one thing the plan holds.

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E201``: A name matches more than one thing on its axis.
    - ``CP-E204``: A gene symbol matches more than one feature ID.
    - ``CP-E208``: A name given to col(...) cannot name anything.
    - ``CP-E210``: A name does not match any column, feature, cell or embedding component of the plan.
    - ``CP-E211``: A feature or cell is read from the default layer, but no step of the plan sets one.
    - ``CP-E214``: An argument that picks how a name is looked up is given a value it does not accept.
    - ``CP-E222``: A name given to col(...) means something on the cells and on the features.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = ResolutionError("CP-E201", name="CD3E", candidates=["meta:CD3E", "log1p:CD3E"])
    >>> error.code
    'CP-E201'
    >>> isinstance(error, ValueError)
    True
    """


class AxisError(CytoplexError, TypeError):
    """An expression mixes the cells and features axes (R5).

    Subclasses `CytoplexError` and `TypeError`. Raised with these codes:

    - ``CP-E202``: A cell expression and a feature expression are combined.
    - ``CP-E223``: The axis= argument does not fit the axis of the expression.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = AxisError("CP-E202", operation="&", cell_expression="cell_column('n_features') > 200", feature_expression="feature_column('highly_variable')")
    >>> error.code
    'CP-E202'
    >>> isinstance(error, TypeError)
    True
    """


class RemovedFeatureError(CytoplexError, ValueError):
    """A feature removed earlier in the plan is read again (R9).

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E203``: A feature removed by a filter is read later in the plan.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = RemovedFeatureError("CP-E203", feature="MALAT1", removed_by="filter_features")
    >>> error.code
    'CP-E203'
    >>> isinstance(error, ValueError)
    True
    """


class StaleColumnError(CytoplexError, ValueError):
    """A derived column is read after its inputs changed upstream.

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E301``: A derived column is read after an upstream step changed its inputs.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = StaleColumnError("CP-E301", column="n_features", changed_by="filter_features")
    >>> error.code
    'CP-E301'
    >>> isinstance(error, ValueError)
    True
    """


class LineageError(CytoplexError, ValueError):
    """A column is asked to be recomputed but records no lineage to recompute it from.

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E302``: A column without lineage is asked to be recomputed.
    - ``CP-E303``: A column with lineage is asked to be recomputed, but the store does not hold the plan that computed it.
    - ``CP-E304``: A store's provenance is asked for the plan that wrote it, but the store holds no such plan.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = LineageError("CP-E302", expression="cell_column('n_features').recompute()", kind="cell column", column="n_features")
    >>> error.code
    'CP-E302'
    >>> isinstance(error, ValueError)
    True
    """


class MemoryLimitError(CytoplexError, MemoryError):
    """A plan cannot run within its memory limit.

    Subclasses `CytoplexError` and `MemoryError`. Raised with these codes:

    - ``CP-E401``: A plan needs more memory than its limit, even with the smallest blocks.
    - ``CP-E402``: A dense array is larger than the max_bytes its caller accepts (R8), or cannot be allocated.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = MemoryLimitError("CP-E401", required_bytes=6000000000, limit_bytes=4000000000)
    >>> error.code
    'CP-E401'
    >>> isinstance(error, MemoryError)
    True
    """


class DeviceError(CytoplexError, RuntimeError):
    """The requested device cannot run part of the plan.

    Subclasses `CytoplexError` and `RuntimeError`. Raised with these codes:

    - ``CP-E501``: The requested device has no kernel for an operation.
    - ``CP-E502``: The CPU executor cannot start the threads it was asked for.
    - ``CP-E504``: The device a plan asks for is not on this machine, or not in this build.
    - ``CP-E505``: A GPU kernel or a copy to or from the GPU failed while a plan ran.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = DeviceError("CP-E501", operation="leiden", device="cuda")
    >>> error.code
    'CP-E501'
    >>> isinstance(error, RuntimeError)
    True
    """


class StoreInputError(CytoplexError, ValueError):
    """Data, names, parameters or selections given to a store writer or reader break the store format (docs/format.md).

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E102``: A layer, embedding, graph or modality name breaks the naming rules of format.md section 2.1.
    - ``CP-E103``: A member with the same name, compared case-insensitively, is already in the store.
    - ``CP-E104``: A store writer parameter (tile or chunk size, compression level) is out of range.
    - ``CP-E105``: A size is above a limit of the store format (format.md section 4.5).
    - ``CP-E106``: A sparse matrix given to a store writer is not valid CSR of the stated shape.
    - ``CP-E111``: The ID column of a cell or feature table holds null or empty IDs.
    - ``CP-E112``: A column of a cell or feature table breaks format.md section 5 (name, dtype or position).
    - ``CP-E114``: A cell or feature selection given to the tile reader is out of range, unsorted or repeats a position.
    - ``CP-E117``: A CellBlock is not valid CSR, or does not fit the store or layer it is written to (format.md sections 4.8 and 10.2).
    - ``CP-E118``: A store writer's target path already exists (format.md section 10.1).
    - ``CP-E119``: A cell or feature table given to a store writer does not have one row per matrix row or column (format.md section 5.1).
    - ``CP-E123``: An export's target path already exists (sink_h5ad, task 2.7).
    - ``CP-E124``: A store holds a name or value the export format cannot hold (sink_h5ad, task 2.7).
    - ``CP-E125``: A remote store URL or one of its storage options cannot be used to open an object store (task 2.8).
    - ``CP-E128``: The groups of an aggregate step cannot become the cells of the aggregated atlas.
    - ``CP-E131``: A store with modalities is given where a store with one matrix is needed (format.md section 2.2).

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = StoreInputError("CP-E102", kind="layer", name="log1p/counts", rule="character '/' is not allowed")
    >>> error.code
    'CP-E102'
    >>> isinstance(error, ValueError)
    True
    """


class CorruptStoreError(CytoplexError, ValueError):
    """A store on disk breaks the store format (docs/format.md).

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E107``: A stored layer breaks the tiled sparse format (format.md section 4).
    - ``CP-E113``: A stored cell or feature table breaks format.md section 5.
    - ``CP-E116``: A path is not a cytoplex store: its root zarr.json is missing or has no format_version (format.md section 3).
    - ``CP-E122``: A store's schema.json is missing, is not JSON, or breaks format.md section 8.
    - ``CP-E126``: A stored embedding or graph breaks the store format (format.md sections 6 and 7), or disagrees with schema.json.
    - ``CP-E127``: A store or .h5ad file was changed on disk after a plan scanned it.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = CorruptStoreError("CP-E107", layer="counts", problem="tile (0, 2): indptr ends at 5 but tile_offsets gives 7 entries")
    >>> error.code
    'CP-E107'
    >>> isinstance(error, ValueError)
    True
    """


class FormatVersionError(CytoplexError, ValueError):
    """A store has a format_version this cytoplex does not read (format.md section 11).

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E115``: A store has a format_version this cytoplex does not read (format.md section 11).

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = FormatVersionError("CP-E115", store="pbmc.cpx", found="0.5", supported=["0.1", "0.2", "0.3", "0.4"])
    >>> error.code
    'CP-E115'
    >>> isinstance(error, ValueError)
    True
    """


class StoreIOError(CytoplexError, RuntimeError):
    """The file system or the Zarr layer failed while reading or writing a store.

    Subclasses `CytoplexError` and `RuntimeError`. Raised with these codes:

    - ``CP-E110``: The file system or the Zarr layer failed while reading or writing a store.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = StoreIOError("CP-E110", operation="write array", path="pbmc.cpx/layers/counts/data", detail="No space left on device (os error 28)")
    >>> error.code
    'CP-E110'
    >>> isinstance(error, RuntimeError)
    True
    """


class MissingMemberError(CytoplexError, LookupError):
    """A layer, embedding, graph or modality is not in the store.

    Subclasses `CytoplexError` and `LookupError`. Raised with these codes:

    - ``CP-E109``: A layer, embedding, graph or modality is not in the store.
    - ``CP-E132``: A store with modalities has none of the name asked for.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = MissingMemberError("CP-E109", kind="layer", name="count", store="pbmc.cpx", suggestions=["counts"])
    >>> error.code
    'CP-E109'
    >>> isinstance(error, LookupError)
    True
    """


class LayerDtypeError(CytoplexError, TypeError):
    """A layer is read with a value dtype other than the one it stores.

    Subclasses `CytoplexError` and `TypeError`. Raised with these codes:

    - ``CP-E108``: A layer is read with a value dtype other than the one it stores.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = LayerDtypeError("CP-E108", layer="counts", stored="uint32", requested="float32")
    >>> error.code
    'CP-E108'
    >>> isinstance(error, TypeError)
    True
    """


class ExpressionError(CytoplexError, TypeError):
    """An expression is given an operand, or used in a context, that it does not support.

    Subclasses `CytoplexError` and `TypeError`. Raised with these codes:

    - ``CP-E205``: An expression operation is given an operand of a dtype or type it does not accept.
    - ``CP-E206``: An expression is used where Python needs True or False.
    - ``CP-E207``: An expression tree is deeper than cytoplex builds.
    - ``CP-E209``: An embedding component is not a non-negative int.
    - ``CP-E212``: An expression is compared with None, which is not a test for missing values.
    - ``CP-E213``: `.recompute()` is called on an expression that is not a plain column read.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = ExpressionError("CP-E205", operation="str.starts_with", accepted="a string expression", got="a numeric expression", operand="cell_column('n_features') + 1")
    >>> error.code
    'CP-E205'
    >>> isinstance(error, TypeError)
    True
    """


class InputFileError(CytoplexError, ValueError):
    """An input file given to convert has a format, encoding or value cytoplex cannot import.

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E120``: An input file given to convert has a format or an encoding cytoplex does not import.
    - ``CP-E121``: An input file given to convert holds a value or a structure that breaks its own format or cannot be stored.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = InputFileError("CP-E120", path="pbmc.h5ad:/X", problem="encoding-type 'awkward-array' is not supported", accepted="store X as an array, csr_matrix or csc_matrix (anndata >= 0.8 writes these)")
    >>> error.code
    'CP-E120'
    >>> isinstance(error, ValueError)
    True
    """


class PlanError(CytoplexError, ValueError):
    """A plan method is given an argument outside what it accepts, or cannot extend this plan.

    Subclasses `CytoplexError` and `ValueError`. Raised with these codes:

    - ``CP-E129``: The samples of a pseudobulk test cannot be fitted (found when the plan runs).
    - ``CP-E133``: The joint level of a store with modalities is written in a form that has no place for them.
    - ``CP-E134``: A plan that changed the cells of the joint level is written, whose modalities still have all of theirs.
    - ``CP-E135``: A plan with one matrix is written in a form for several modalities.
    - ``CP-E136``: The samples of a differential abundance test cannot be compared (found when the plan runs).
    - ``CP-E137``: The cells of a test along a numeric column cannot be fitted (found when the plan runs).
    - ``CP-E215``: A plan method is given an argument value outside what it accepts.
    - ``CP-E216``: A plan that ends in a sink is extended with another step.
    - ``CP-E217``: Text given to from_json is not a plan JSON, or breaks its format.
    - ``CP-E218``: A plan JSON has a version this cytoplex does not read.
    - ``CP-E219``: peek() is called on a plan whose cell table cannot be read from metadata alone.
    - ``CP-E220``: A step called without into= would write its default name, which the plan already has.
    - ``CP-E221``: Atlas.shape is read after a filter, when only an upper bound of a size is known.
    - ``CP-E224``: An atlas has too few of the features the reference's PCA uses (transfer_labels).
    - ``CP-E225``: New cells cannot be projected into a reference store's PCA (transfer_labels).

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = PlanError("CP-E129", condition="condition", problem="2 samples for 2 coefficients leave no replicate to estimate a dispersion", fix="aggregate more samples per condition, or drop a covariate")
    >>> error.code
    'CP-E129'
    >>> isinstance(error, ValueError)
    True
    """


class RunCancelledError(CytoplexError, RuntimeError):
    """A run was cancelled before it finished (Ctrl-C, or its progress callback raised).

    Subclasses `CytoplexError` and `RuntimeError`. Raised with these codes:

    - ``CP-E503``: A run was cancelled before it finished.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = RunCancelledError("CP-E503", done=4096, total=16384)
    >>> error.code
    'CP-E503'
    >>> isinstance(error, RuntimeError)
    True
    """


class PlotNotFoundError(CytoplexError, AttributeError):
    """`Atlas.pl` has no plot of that name for an atlas.

    Subclasses `CytoplexError` and `AttributeError`. Raised with these codes:

    - ``CP-E701``: A name asked of `Atlas.pl` is not a plot of an atlas.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = PlotNotFoundError("CP-E701", name="umpa", problem="cellestial has no such plot of an atlas", suggestions=["umap"], solution="check the spelling")
    >>> error.code
    'CP-E701'
    >>> isinstance(error, AttributeError)
    True
    """


class PackageVersionError(CytoplexError, ImportError):
    """An optional package is installed in a version this cytoplex cannot use.

    Subclasses `CytoplexError` and `ImportError`. Raised with these codes:

    - ``CP-E702``: An optional package is older than this cytoplex needs.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = PackageVersionError("CP-E702", feature="atlas.pl", package="cellestial", least="1.1.1", version="1.1.0")
    >>> error.code
    'CP-E702'
    >>> isinstance(error, ImportError)
    True
    """


class NotImplementedYetError(CytoplexError, NotImplementedError):
    """A documented method is not implemented yet in this cytoplex version; its task in the implementation plan adds it.

    Subclasses `CytoplexError` and `NotImplementedError`. Raised with these codes:

    - ``CP-E601``: A documented method is called before the task that implements it is done.

    See `CytoplexError` for the parameters and attributes.

    Examples
    --------
    >>> error = NotImplementedYetError("CP-E601", method="Matrix.to_scipy", task="7.5")
    >>> error.code
    'CP-E601'
    >>> isinstance(error, NotImplementedError)
    True
    """


_REGISTRY: Final[dict[str, _Entry]] = {
    "CP-E101": _Entry(
        class_name="DuplicateIdError",
        message="the {axis} table has {n_duplicated} IDs that occur more than once, first: {ids}",
        hint="IDs on the {axis} axis must be unique (exact byte comparison); drop or rename the duplicates before writing, or import with on_duplicate_ids='suffix' to make them unique",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e101",
        fields=(
            _Field("axis", "str"),
            _Field("n_duplicated", "int"),
            _Field("ids", "list[str]"),
        ),
    ),
    "CP-E102": _Entry(
        class_name="StoreInputError",
        message="invalid {kind} name '{name}': {rule}",
        hint="use 1 to 64 characters from A-Z a-z 0-9 _ . - that do not start with . or __, do not end with . and are neither zarr.json nor a Windows device name such as CON",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e102",
        fields=(
            _Field("kind", "str"),
            _Field("name", "str"),
            _Field("rule", "str"),
        ),
    ),
    "CP-E103": _Entry(
        class_name="StoreInputError",
        message="{kind} '{name}' already exists in the store as '{existing}'",
        hint="choose another name (for X of an AnnData or .h5ad file, with layer=); names are compared case-insensitively because macOS and Windows file systems are",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e103",
        fields=(
            _Field("kind", "str"),
            _Field("name", "str"),
            _Field("existing", "str"),
        ),
    ),
    "CP-E104": _Entry(
        class_name="StoreInputError",
        message="invalid {parameter} = {value}",
        hint="{parameter} must be {accepted}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e104",
        fields=(
            _Field("parameter", "str"),
            _Field("value", "str"),
            _Field("accepted", "str"),
        ),
    ),
    "CP-E105": _Entry(
        class_name="StoreInputError",
        message="{quantity} is {value}, above the format limit of {limit}",
        hint="{advice} to stay within the limits of format.md section 4.5",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e105",
        fields=(
            _Field("quantity", "str"),
            _Field("value", "int"),
            _Field("limit", "int"),
            _Field("advice", "str"),
        ),
    ),
    "CP-E106": _Entry(
        class_name="StoreInputError",
        message="invalid sparse matrix for layer '{layer}': {problem}",
        hint="pass CSR with indptr of length n_cells + 1 starting at 0 and non-decreasing, and sorted, unique feature indices below n_features in each row (format.md section 4.3)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e106",
        fields=(
            _Field("layer", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E107": _Entry(
        class_name="CorruptStoreError",
        message="layer '{layer}' is corrupt: {problem}",
        hint="the store breaks docs/format.md section 4; rewrite the layer with cytoplex, or report a bug if cytoplex wrote it",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e107",
        fields=(
            _Field("layer", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E108": _Entry(
        class_name="LayerDtypeError",
        message="layer '{layer}' stores {stored} values, not {requested}",
        hint="read layer '{layer}' as {stored}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e108",
        fields=(
            _Field("layer", "str"),
            _Field("stored", "str"),
            _Field("requested", "str"),
        ),
    ),
    "CP-E109": _Entry(
        class_name="MissingMemberError",
        message="no {kind} named '{name}' in the store at '{store}'{suggestions}",
        hint="check the name against the store's schema; names are case-sensitive when read",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e109",
        fields=(
            _Field("kind", "str"),
            _Field("name", "str"),
            _Field("store", "str"),
            _Field("suggestions", "suggestions"),
        ),
    ),
    "CP-E110": _Entry(
        class_name="StoreIOError",
        message="could not {operation} '{path}': {detail}",
        hint="check that the path exists, that you may read and write it, and that the disk is not full",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e110",
        fields=(
            _Field("operation", "str"),
            _Field("path", "str"),
            _Field("detail", "str"),
        ),
    ),
    "CP-E111": _Entry(
        class_name="StoreInputError",
        message="the {axis} table has {n_invalid} {problem} IDs, first at rows {rows}",
        hint="every {axis} ID must be a non-null, non-empty string; fill or drop those rows before writing",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e111",
        fields=(
            _Field("axis", "str"),
            _Field("n_invalid", "int"),
            _Field("problem", "str"),
            _Field("rows", "list[str]"),
        ),
    ),
    "CP-E112": _Entry(
        class_name="StoreInputError",
        message="column '{column}' of the {axis} table {problem}",
        hint="{accepted} (format.md section 5)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e112",
        fields=(
            _Field("axis", "str"),
            _Field("column", "str"),
            _Field("problem", "str"),
            _Field("accepted", "str"),
        ),
    ),
    "CP-E113": _Entry(
        class_name="CorruptStoreError",
        message="table '{path}' is corrupt: {problem}",
        hint="the store breaks docs/format.md section 5; rewrite the table with cytoplex, or report a bug if cytoplex wrote it",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e113",
        fields=(
            _Field("path", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E114": _Entry(
        class_name="StoreInputError",
        message="invalid {axis} selection: {problem}",
        hint="select {axis} by sorted, unique table positions below {n_axis}; the plan canonicalises other orders and repeats (format.md section 4.8)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e114",
        fields=(
            _Field("axis", "str"),
            _Field("problem", "str"),
            _Field("n_axis", "int"),
        ),
    ),
    "CP-E115": _Entry(
        class_name="FormatVersionError",
        message="the store at '{store}' has format_version '{found}', but this cytoplex reads only {supported}",
        hint="open the store with the cytoplex version that wrote it, or rewrite it with this one",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e115",
        fields=(
            _Field("store", "str"),
            _Field("found", "str"),
            _Field("supported", "list[str]"),
        ),
    ),
    "CP-E116": _Entry(
        class_name="CorruptStoreError",
        message="'{store}' is not a cytoplex store: {problem}",
        hint="check the path; a cytoplex store has a root zarr.json with attributes.cytoplex.format_version, written last, so an interrupted write leaves none. scan also reads .h5ad files and the .zarr folders anndata >= 0.8 writes (their root has encoding-type 'anndata')",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e116",
        fields=(
            _Field("store", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E117": _Entry(
        class_name="StoreInputError",
        message="invalid CellBlock ({context}): {problem}",
        hint="build CellBlocks with indptr starting at 0, non-decreasing and ending at nnz, and sorted, unique feature positions below n_features in each row; a store writer also needs one block per layer, in layer order, over all features of the store, with the layer's dtype and the same rows in every layer",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e117",
        fields=(
            _Field("context", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E118": _Entry(
        class_name="StoreInputError",
        message="cannot write a store to '{path}': {problem}",
        hint="choose another path, remove the existing one first, or write with overwrite=True to replace an existing cytoplex store that is not an input (it is replaced only after the new store is complete)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e118",
        fields=(
            _Field("path", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E119": _Entry(
        class_name="StoreInputError",
        message="the {axis} table has {n_rows} rows, but the matrix has {n_axis} {axis}",
        hint="pass one {axis} table row per matrix {axis} entry, in matrix order",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e119",
        fields=(
            _Field("axis", "str"),
            _Field("n_rows", "int"),
            _Field("n_axis", "int"),
        ),
    ),
    "CP-E120": _Entry(
        class_name="InputFileError",
        message="cannot import '{path}': {problem}",
        hint="{accepted} (see the cytoplex.convert docstring for the inputs it reads)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e120",
        fields=(
            _Field("path", "str"),
            _Field("problem", "str"),
            _Field("accepted", "str"),
        ),
    ),
    "CP-E121": _Entry(
        class_name="InputFileError",
        message="invalid input '{path}' at {location}: {problem}",
        hint="{advice}, then convert again",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e121",
        fields=(
            _Field("path", "str"),
            _Field("location", "str"),
            _Field("problem", "str"),
            _Field("advice", "str"),
        ),
    ),
    "CP-E122": _Entry(
        class_name="CorruptStoreError",
        message="schema.json of the store at '{store}' is invalid: {problem}",
        hint="the store breaks docs/format.md section 8; write the store again with cytoplex, or report a bug if cytoplex wrote it",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e122",
        fields=(
            _Field("store", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E123": _Entry(
        class_name="StoreInputError",
        message="cannot write '{path}': {problem}",
        hint="choose another path, remove the existing one first, or pass overwrite=True to replace an existing file that is not an input (it is replaced only after the new file is complete; a directory is never replaced)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e123",
        fields=(
            _Field("path", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E124": _Entry(
        class_name="StoreInputError",
        message="cannot export {location} to '{path}': {problem}",
        hint="{advice}, then export again",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e124",
        fields=(
            _Field("location", "str"),
            _Field("path", "str"),
            _Field("problem", "str"),
            _Field("advice", "str"),
        ),
    ),
    "CP-E125": _Entry(
        class_name="StoreInputError",
        message="cannot open remote store '{url}': {problem}",
        hint="{advice}, then open the store again",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e125",
        fields=(
            _Field("url", "str"),
            _Field("problem", "str"),
            _Field("advice", "str"),
        ),
    ),
    "CP-E126": _Entry(
        class_name="CorruptStoreError",
        message="{kind} '{name}' is corrupt: {problem}",
        hint="the store breaks docs/format.md sections 6 and 7; write the {kind} again with cytoplex, or report a bug if cytoplex wrote it",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e126",
        fields=(
            _Field("kind", "str"),
            _Field("name", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E127": _Entry(
        class_name="CorruptStoreError",
        message="'{store}' changed since it was scanned: {problem}",
        hint="scan it again and rebuild the plan; a plan answers from the data as it was when scanned",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e127",
        fields=(
            _Field("store", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E128": _Entry(
        class_name="StoreInputError",
        message="aggregate(by='{by}') cannot make its groups into cells: {problem}",
        hint="change those values before aggregate (with_cells(...) to rename or recode them, filter(...) to drop their cells), or group by another column",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e128",
        fields=(
            _Field("by", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E129": _Entry(
        class_name="PlanError",
        message="differential_expression(condition='{condition}') cannot fit its samples: {problem}",
        hint="to fit, {fix}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e129",
        fields=(
            _Field("condition", "str"),
            _Field("problem", "str"),
            _Field("fix", "str"),
        ),
    ),
    "CP-E130": _Entry(
        class_name="DuplicateIdError",
        message="aggregate(by=[{by}]) names two groups '{name}': the values ({first}) and ({second}) both join to it with '_'",
        hint="the groups become cells, and cell IDs are unique: recode one of the columns before aggregate so no two combinations join to one name (with_cells(...) to replace '_' in its values, for example), or group by fewer columns",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e130",
        fields=(
            _Field("by", "str"),
            _Field("name", "str"),
            _Field("first", "str"),
            _Field("second", "str"),
        ),
    ),
    "CP-E131": _Entry(
        class_name="StoreInputError",
        message="the store at '{store}' keeps its data in modalities ({modalities}), so there is no single matrix to read",
        hint="work on one modality, for example cytoplex.scan('{store}').modality('{modality}'); a call that takes the path of a store takes the modality's own, '{folder}'",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e131",
        fields=(
            _Field("store", "str"),
            _Field("modalities", "list[str]"),
            _Field("modality", "str"),
            _Field("folder", "str"),
        ),
    ),
    "CP-E132": _Entry(
        class_name="MissingMemberError",
        message="no modality named '{name}' in the store at '{store}'; it has {modalities}",
        hint="pass one of these names: {modalities}; they are case-sensitive",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e132",
        fields=(
            _Field("name", "str"),
            _Field("store", "str"),
            _Field("modalities", "list[str]"),
        ),
    ),
    "CP-E133": _Entry(
        class_name="PlanError",
        message="{method} cannot write a plan on the store at '{store}': its modalities ({modalities}) would be left out",
        hint="write one modality on its own, starting from modality('{modality}'), save them all together with sink_h5mu (a MuData file) or sink_zarr, or take the joint results out: cells.to_polars(), embedding(...).to_numpy()",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e133",
        fields=(
            _Field("method", "str"),
            _Field("store", "str"),
            _Field("modalities", "list[str]"),
            _Field("modality", "str"),
        ),
    ),
    "CP-E134": _Entry(
        class_name="PlanError",
        message="sink_zarr and sink_h5mu cannot write this plan on the store at '{store}': {step} changed its cells, which its modalities ({modalities}) would not follow",
        hint="filter each modality instead, starting from modality('{modality}'), and save them together with cytoplex.sink_modalities; steps that keep the cells, such as neighbors and leiden, can then follow on the new store",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e134",
        fields=(
            _Field("store", "str"),
            _Field("step", "str"),
            _Field("modalities", "list[str]"),
            _Field("modality", "str"),
        ),
    ),
    "CP-E135": _Entry(
        class_name="PlanError",
        message="{method} writes a store with modalities, and the plan on '{store}' has one matrix",
        hint="write it with sink_h5ad; to put several atlases in one file, save them as one store with cytoplex.sink_modalities first",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e135",
        fields=(
            _Field("method", "str"),
            _Field("store", "str"),
        ),
    ),
    "CP-E136": _Entry(
        class_name="PlanError",
        message="differential_abundance(condition='{condition}') cannot compare its samples: {problem}",
        hint="to compare them, {fix}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e136",
        fields=(
            _Field("condition", "str"),
            _Field("problem", "str"),
            _Field("fix", "str"),
        ),
    ),
    "CP-E137": _Entry(
        class_name="PlanError",
        message="differential_expression_along(column='{column}') cannot fit its cells: {problem}",
        hint="to fit them, {fix}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e137",
        fields=(
            _Field("column", "str"),
            _Field("problem", "str"),
            _Field("fix", "str"),
        ),
    ),
    "CP-E201": _Entry(
        class_name="ResolutionError",
        message="ambiguous name '{name}': it matches {candidates}",
        hint="pass one full name instead, one of {candidates}; where two share a full name, use cell_column(...) or feature_column(...), col(..., layer=...), or cell_embedding(...) or feature_embedding(...)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e201",
        fields=(
            _Field("name", "str"),
            _Field("candidates", "list[str]"),
        ),
    ),
    "CP-E202": _Entry(
        class_name="AxisError",
        message="'{operation}' mixes a cell expression ({cell_expression}) with a feature expression ({feature_expression})",
        hint="combine expressions of one axis only: cell_column(...) with cell_column(...), feature_column(...) with feature_column(...)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e202",
        fields=(
            _Field("operation", "str"),
            _Field("cell_expression", "str"),
            _Field("feature_expression", "str"),
        ),
    ),
    "CP-E203": _Entry(
        class_name="RemovedFeatureError",
        message="feature '{feature}' was removed by '{removed_by}' earlier in the plan",
        hint="read '{feature}' before '{removed_by}', or change the filter to keep it",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e203",
        fields=(
            _Field("feature", "str"),
            _Field("removed_by", "str"),
        ),
    ),
    "CP-E204": _Entry(
        class_name="ResolutionError",
        message="symbol '{symbol}' matches more than one feature: {feature_ids}",
        hint="name the feature by its ID, one of {feature_ids}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e204",
        fields=(
            _Field("symbol", "str"),
            _Field("feature_ids", "list[str]"),
        ),
    ),
    "CP-E205": _Entry(
        class_name="ExpressionError",
        message="'{operation}' needs {accepted}, got {got}: {operand}",
        hint="pass {accepted} to '{operation}', or use an operation that accepts {got}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e205",
        fields=(
            _Field("operation", "str"),
            _Field("accepted", "str"),
            _Field("got", "str"),
            _Field("operand", "str"),
        ),
    ),
    "CP-E206": _Entry(
        class_name="ExpressionError",
        message="the truth value of an expression is ambiguous: {expression}",
        hint="combine conditions with &, | and ~ instead of and, or and not, and write a < b < c as (a < b) & (b < c); an expression is evaluated only when the plan runs",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e206",
        fields=(_Field("expression", "str"),),
    ),
    "CP-E207": _Entry(
        class_name="ExpressionError",
        message="'{operation}' would make an expression {depth} levels deep; the limit is {limit}",
        hint="build long chains as a balanced tree, combining pairs and then pairs of pairs, instead of adding one term at a time",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e207",
        fields=(
            _Field("operation", "str"),
            _Field("depth", "int"),
            _Field("limit", "int"),
        ),
    ),
    "CP-E208": _Entry(
        class_name="ResolutionError",
        message="invalid name '{name}' in col(...): {problem}",
        hint="write a short name such as 'CD3E' or 'cluster', or a full name '<prefix>:<name>' such as 'log1p:CD3E' or 'meta:cluster'",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e208",
        fields=(
            _Field("name", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E209": _Entry(
        class_name="ExpressionError",
        message="'{constructor}' needs a non-negative int component (0-based), got {got}: {component}",
        hint="pass the component as an int from 0, such as {constructor}('{name}', 0) for the first one",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e209",
        fields=(
            _Field("constructor", "str"),
            _Field("name", "str"),
            _Field("got", "str"),
            _Field("component", "str"),
        ),
    ),
    "CP-E210": _Entry(
        class_name="ResolutionError",
        message="unknown {kind} '{name}' in {expression}: {problem}{suggestions}",
        hint="names are matched exactly, case included; check '{name}' against the store's schema, and name a feature by its symbol alone with col(symbol, by='symbol')",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e210",
        fields=(
            _Field("kind", "str"),
            _Field("name", "str"),
            _Field("expression", "str"),
            _Field("problem", "str"),
            _Field("suggestions", "suggestions"),
        ),
    ),
    "CP-E211": _Entry(
        class_name="ResolutionError",
        message="{expression} reads the default layer, but no step of the plan sets one",
        hint="set one with .with_default_layer(...) before resolving, or name the layer; the store has {layers}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e211",
        fields=(
            _Field("expression", "str"),
            _Field("layers", "list[str]"),
        ),
    ),
    "CP-E212": _Entry(
        class_name="ExpressionError",
        message="'{operation}' with None does not test for missing values: {expression}",
        hint="write {suggestion} instead; missing values are null (R9)",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e212",
        fields=(
            _Field("operation", "str"),
            _Field("expression", "str"),
            _Field("suggestion", "str"),
        ),
    ),
    "CP-E213": _Entry(
        class_name="ExpressionError",
        message="'.recompute()' needs a plain column read such as {example}, got {expression}",
        hint="call .recompute() on the column read itself, then build on the result: write {example} first",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e213",
        fields=(
            _Field("expression", "str"),
            _Field("example", "str"),
        ),
    ),
    "CP-E214": _Entry(
        class_name="ResolutionError",
        message="{function}(..., {parameter}={value}) is not accepted",
        hint="{parameter} takes one of {accepted}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e214",
        fields=(
            _Field("function", "str"),
            _Field("parameter", "str"),
            _Field("value", "str"),
            _Field("accepted", "list[str]"),
        ),
    ),
    "CP-E215": _Entry(
        class_name="PlanError",
        message="{function}(..., {parameter}={value}) is invalid: {problem}",
        hint="pass {accepted} as {parameter}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e215",
        fields=(
            _Field("function", "str"),
            _Field("parameter", "str"),
            _Field("value", "str"),
            _Field("problem", "str"),
            _Field("accepted", "str"),
        ),
    ),
    "CP-E216": _Entry(
        class_name="PlanError",
        message="'{method}' cannot follow '{sink}': a plan ends at its sink",
        hint="add '{method}' before '{sink}', or build a new plan from the store that '{sink}' writes",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e216",
        fields=(
            _Field("method", "str"),
            _Field("sink", "str"),
        ),
    ),
    "CP-E217": _Entry(
        class_name="PlanError",
        message="the plan JSON is invalid at {location}: {problem}",
        hint="pass the text Atlas.to_json() wrote, unchanged; to change a plan, build it with plan methods and write it again",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e217",
        fields=(
            _Field("location", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E218": _Entry(
        class_name="PlanError",
        message="the plan JSON has version {found}, but this cytoplex reads only version {supported}",
        hint="load it with the cytoplex version that wrote it, or build the plan again with this one and write it with Atlas.to_json()",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e218",
        fields=(
            _Field("found", "int"),
            _Field("supported", "int"),
        ),
    ),
    "CP-E219": _Entry(
        class_name="PlanError",
        message="peek() reads metadata only, but this plan's cell table needs '{member}', which '{step}' reads",
        hint="run the plan for its cell table with cells.to_polars() or select(...), or call peek() on the plan before '{step}'",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e219",
        fields=(
            _Field("step", "str"),
            _Field("member", "str"),
        ),
    ),
    "CP-E220": _Entry(
        class_name="PlanError",
        message="{method}() without into= writes the {kind} '{name}', but the plan already has a {kind} '{existing}'",
        hint="pass into= with a new name (such as into='{name}_2'), or into='{existing}' to replace it",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e220",
        fields=(
            _Field("method", "str"),
            _Field("kind", "str"),
            _Field("name", "str"),
            _Field("existing", "str"),
        ),
    ),
    "CP-E221": _Entry(
        class_name="PlanError",
        message="shape reads no data, but this plan filters its {axis}, so only an upper bound of {bound} {axis} is known before it runs",
        hint="count them with {counter}(), which runs the plan, or read shape before the filter",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e221",
        fields=(
            _Field("axis", "str"),
            _Field("bound", "int"),
            _Field("counter", "str"),
        ),
    ),
    "CP-E222": _Entry(
        class_name="ResolutionError",
        message="'{name}' in {operation}() names something on both axes: {cell_match} and {feature_match}",
        hint="say which with axis='cells' or axis='features', or write the one you mean, such as {cell_match} or {feature_match}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e222",
        fields=(
            _Field("name", "str"),
            _Field("operation", "str"),
            _Field("cell_match", "str"),
            _Field("feature_match", "str"),
        ),
    ),
    "CP-E223": _Entry(
        class_name="AxisError",
        message="{operation}(..., axis='{axis}') does not fit {expression}, an expression of the {expected}",
        hint="leave axis out, or pass axis='{expected}'; to work on the {axis}, write an expression of the {axis}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e223",
        fields=(
            _Field("operation", "str"),
            _Field("axis", "str"),
            _Field("expression", "str"),
            _Field("expected", "str"),
        ),
    ),
    "CP-E224": _Entry(
        class_name="PlanError",
        message="the atlas has {found} of the {features} features the PCA of the reference '{reference}' uses, fewer than min_overlap={min_overlap} asks for; missing: {missing}",
        hint="check that both have the same feature IDs (Ensembl IDs or symbols) and genome, and that no earlier step dropped the reference's features; a lower min_overlap accepts it, and each missing feature then counts as its mean in the reference",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e224",
        fields=(
            _Field("reference", "str"),
            _Field("found", "int"),
            _Field("features", "int"),
            _Field("min_overlap", "str"),
            _Field("missing", "str"),
        ),
    ),
    "CP-E225": _Entry(
        class_name="PlanError",
        message="transfer_labels cannot project cells into the reference '{reference}': {problem}",
        hint="to use it, {fix}",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e225",
        fields=(
            _Field("reference", "str"),
            _Field("problem", "str"),
            _Field("fix", "str"),
        ),
    ),
    "CP-E301": _Entry(
        class_name="StaleColumnError",
        message="column '{column}' was computed before '{changed_by}' changed its inputs",
        hint="call .recompute() on '{column}' after '{changed_by}', or read it before that step",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e301",
        fields=(
            _Field("column", "str"),
            _Field("changed_by", "str"),
        ),
    ),
    "CP-E302": _Entry(
        class_name="LineageError",
        message="{expression} asks to recompute {kind} '{column}', but the store records no lineage for it",
        hint="only derived columns written by cytoplex record their lineage (schema.json); read '{column}' as stored, or compute it again from the matrix",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e302",
        fields=(
            _Field("expression", "str"),
            _Field("kind", "str"),
            _Field("column", "str"),
        ),
    ),
    "CP-E303": _Entry(
        class_name="LineageError",
        message="{expression} asks to recompute {kind} '{column}', but {problem}",
        hint="only stores written by a cytoplex sink hold the plan that computed a column (provenance.json); read '{column}' as stored, or compute it again from the matrix",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e303",
        fields=(
            _Field("expression", "str"),
            _Field("kind", "str"),
            _Field("column", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E304": _Entry(
        class_name="LineageError",
        message="provenance() cannot rebuild the plan that wrote store '{store}': {problem}",
        hint="only stores written by sink_zarr hold the plan that made them; a store from convert records its input file instead (metadata()['source']), and in one from sink_modalities each modality holds its own plan",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e304",
        fields=(
            _Field("store", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E401": _Entry(
        class_name="MemoryLimitError",
        message="the plan needs at least {required_bytes} bytes but memory_limit is {limit_bytes} bytes",
        hint="raise memory_limit to at least {required_bytes} bytes, or select fewer cells or features before this step",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e401",
        fields=(
            _Field("required_bytes", "int"),
            _Field("limit_bytes", "int"),
        ),
    ),
    "CP-E402": _Entry(
        class_name="MemoryLimitError",
        message="'{method}' cannot allocate a dense {n_rows} x {n_columns} array of {required_bytes} bytes: {problem}",
        hint="select fewer cells or features first, take a sparse copy with to_scipy(), or raise max_bytes if the memory is there",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e402",
        fields=(
            _Field("method", "str"),
            _Field("n_rows", "int"),
            _Field("n_columns", "int"),
            _Field("required_bytes", "int"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E501": _Entry(
        class_name="DeviceError",
        message="no {device} kernel for '{operation}'",
        hint="pass device='auto' to fall back to the CPU for this step, or device='cpu'",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e501",
        fields=(
            _Field("operation", "str"),
            _Field("device", "str"),
        ),
    ),
    "CP-E502": _Entry(
        class_name="DeviceError",
        message="could not start {threads} executor threads: {problem}",
        hint="pass fewer threads, or raise the process's limit on threads",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e502",
        fields=(
            _Field("threads", "int"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E503": _Entry(
        class_name="RunCancelledError",
        message="the run was cancelled after {done} of {total} cell rows were streamed",
        hint="run the plan again to compute it; a cancelled run returns and writes nothing",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e503",
        fields=(
            _Field("done", "int"),
            _Field("total", "int"),
        ),
    ),
    "CP-E504": _Entry(
        class_name="DeviceError",
        message="the plan asks for device '{device}', but {problem} (found: {found})",
        hint="pass on(device='auto') to use the GPU found, if any, and the CPU for the rest, or on(device='cpu'); explain() shows each step's device",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e504",
        fields=(
            _Field("device", "str"),
            _Field("problem", "str"),
            _Field("found", "str"),
        ),
    ),
    "CP-E505": _Entry(
        class_name="DeviceError",
        message="the {device} kernel for '{operation}' failed: {problem}",
        hint="run the plan with on(device='cpu'); if the GPU ran out of memory, pass a smaller memory_limit so blocks are smaller",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e505",
        fields=(
            _Field("device", "str"),
            _Field("operation", "str"),
            _Field("problem", "str"),
        ),
    ),
    "CP-E601": _Entry(
        class_name="NotImplementedYetError",
        message="'{method}' is not implemented yet: it arrives with task {task} of the implementation plan",
        hint="inspect the data without reading it through names(), schema() and estimate() until then",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e601",
        fields=(
            _Field("method", "str"),
            _Field("task", "str"),
        ),
    ),
    "CP-E701": _Entry(
        class_name="PlotNotFoundError",
        message="atlas.pl has no plot '{name}': {problem}{suggestions}",
        hint="{solution}; dir(atlas.pl) lists the plots",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e701",
        fields=(
            _Field("name", "str"),
            _Field("problem", "str"),
            _Field("suggestions", "suggestions"),
            _Field("solution", "str"),
        ),
    ),
    "CP-E702": _Entry(
        class_name="PackageVersionError",
        message="{feature} needs {package} {least} or later, and {version} is installed",
        hint="upgrade it: pip install --upgrade 'cytoplex[plot]'",
        docs_url="https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e702",
        fields=(
            _Field("feature", "str"),
            _Field("package", "str"),
            _Field("least", "str"),
            _Field("version", "str"),
        ),
    ),
}
