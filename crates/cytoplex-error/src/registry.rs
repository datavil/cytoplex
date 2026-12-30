//! The registered cytoplex errors. GENERATED from errors.toml by scripts/error_registry.py. Do not edit.

use crate::{FieldValue, did_you_mean, quoted_list};

/// Every cytoplex error: one variant per registered `CP-Exxx` code in `errors.toml`.
///
/// `Display` gives `CP-Exxx: <message>`; [`CytoplexError::hint`] says how to fix it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CytoplexError {
    /// CP-E101: IDs written to a store are not unique.
    #[error("CP-E101: the {axis} table has {n_duplicated} IDs that occur more than once, first: {}", quoted_list(.ids))]
    DuplicateIds {
        /// The axis, `cells` or `features`.
        axis: String,
        /// How many distinct IDs occur more than once.
        n_duplicated: u64,
        /// The first duplicated IDs, in the order they repeat (at most 5).
        ids: Vec<String>,
    },
    /// CP-E102: A layer, embedding, graph or modality name breaks the naming rules of format.md section 2.1.
    #[error("CP-E102: invalid {kind} name '{name}': {rule}")]
    InvalidMemberName {
        /// The member kind: `layer`, `embedding`, `graph` or `modality`.
        kind: String,
        /// The name as given.
        name: String,
        /// The rule it breaks.
        rule: String,
    },
    /// CP-E103: A member with the same name, compared case-insensitively, is already in the store.
    #[error("CP-E103: {kind} '{name}' already exists in the store as '{existing}'")]
    MemberExists {
        /// The member kind: `layer`, `embedding`, `graph` or `modality`; `concat` puts the modality it is in before it.
        kind: String,
        /// The name as given.
        name: String,
        /// The name already in the store.
        existing: String,
    },
    /// CP-E104: A store writer parameter (tile or chunk size, compression level) is out of range.
    #[error("CP-E104: invalid {parameter} = {value}")]
    InvalidParameter {
        /// The parameter name.
        parameter: String,
        /// The value given.
        value: String,
        /// What the parameter accepts.
        accepted: String,
    },
    /// CP-E105: A size is above a limit of the store format (format.md section 4.5).
    #[error("CP-E105: {quantity} is {value}, above the format limit of {limit}")]
    LimitExceeded {
        /// What is too large.
        quantity: String,
        /// Its value.
        value: u64,
        /// The largest value allowed.
        limit: u64,
        /// How to get under the limit.
        advice: String,
    },
    /// CP-E106: A sparse matrix given to a store writer is not valid CSR of the stated shape.
    #[error("CP-E106: invalid sparse matrix for layer '{layer}': {problem}")]
    InvalidSparseMatrix {
        /// The layer being written.
        layer: String,
        /// What is wrong and where.
        problem: String,
    },
    /// CP-E107: A stored layer breaks the tiled sparse format (format.md section 4).
    #[error("CP-E107: layer '{layer}' is corrupt: {problem}")]
    CorruptLayer {
        /// The layer being read.
        layer: String,
        /// The invariant that fails and where.
        problem: String,
    },
    /// CP-E108: A layer is read with a value dtype other than the one it stores.
    #[error("CP-E108: layer '{layer}' stores {stored} values, not {requested}")]
    LayerDtype {
        /// The layer being read.
        layer: String,
        /// The Zarr dtype of its data array.
        stored: String,
        /// The dtype asked for.
        requested: String,
    },
    /// CP-E109: A layer, embedding, graph or modality is not in the store.
    #[error("CP-E109: no {kind} named '{name}' in the store at '{store}'{}", did_you_mean(.suggestions))]
    MissingMember {
        /// The member kind: `layer`, `embedding`, `graph` or `modality`.
        kind: String,
        /// The name asked for.
        name: String,
        /// The store path.
        store: String,
        /// Up to three members of that kind whose names are closest to `name` (Jaro-Winkler, task 8.2), best first; empty when none is close.
        suggestions: Box<[String]>,
    },
    /// CP-E110: The file system or the Zarr layer failed while reading or writing a store.
    #[error("CP-E110: could not {operation} '{path}': {detail}")]
    StoreIo {
        /// What was being done.
        operation: String,
        /// The store path or node.
        path: String,
        /// The underlying error.
        detail: String,
    },
    /// CP-E111: The ID column of a cell or feature table holds null or empty IDs.
    #[error("CP-E111: the {axis} table has {n_invalid} {problem} IDs, first at rows {}", quoted_list(.rows))]
    InvalidIds {
        /// The axis, `cells` or `features`.
        axis: String,
        /// How many IDs are invalid.
        n_invalid: u64,
        /// What is wrong with them: `null` or `empty`.
        problem: String,
        /// The first rows (0-based) with such an ID (at most 5).
        rows: Vec<String>,
    },
    /// CP-E112: A column of a cell or feature table breaks format.md section 5 (name, dtype or position).
    #[error("CP-E112: column '{column}' of the {axis} table {problem}")]
    InvalidTableColumn {
        /// The axis, `cells` or `features`.
        axis: String,
        /// The column name.
        column: String,
        /// What is wrong.
        problem: String,
        /// What would be accepted.
        accepted: String,
    },
    /// CP-E113: A stored cell or feature table breaks format.md section 5.
    #[error("CP-E113: table '{path}' is corrupt: {problem}")]
    CorruptTable {
        /// The table file.
        path: String,
        /// The invariant that fails.
        problem: String,
    },
    /// CP-E114: A cell or feature selection given to the tile reader is out of range, unsorted or repeats a position.
    #[error("CP-E114: invalid {axis} selection: {problem}")]
    InvalidSelection {
        /// The axis, `cells` or `features`.
        axis: String,
        /// What is wrong and where in the selection.
        problem: String,
        /// The axis length of the store.
        n_axis: u64,
    },
    /// CP-E115: A store has a format_version this cytoplex does not read (format.md section 11).
    #[error("CP-E115: the store at '{store}' has format_version '{found}', but this cytoplex reads only {}", quoted_list(.supported))]
    UnsupportedFormatVersion {
        /// The store path.
        store: String,
        /// The store's format_version.
        found: String,
        /// The format versions this cytoplex reads.
        supported: Vec<String>,
    },
    /// CP-E116: A path is not a cytoplex store: its root zarr.json is missing or has no format_version (format.md section 3).
    #[error("CP-E116: '{store}' is not a cytoplex store: {problem}")]
    NotAStore {
        /// The store path.
        store: String,
        /// What is missing or wrong.
        problem: String,
    },
    /// CP-E117: A CellBlock is not valid CSR, or does not fit the store or layer it is written to (format.md sections 4.8 and 10.2).
    #[error("CP-E117: invalid CellBlock ({context}): {problem}")]
    InvalidCellBlock {
        /// Where the block was given: the constructor, or the writer layer.
        context: String,
        /// What is wrong and where (row, position).
        problem: String,
    },
    /// CP-E118: A store writer's target path already exists (format.md section 10.1).
    #[error("CP-E118: cannot write a store to '{path}': {problem}")]
    StoreExists {
        /// The target path.
        path: String,
        /// What is there.
        problem: String,
    },
    /// CP-E119: A cell or feature table given to a store writer does not have one row per matrix row or column (format.md section 5.1).
    #[error("CP-E119: the {axis} table has {n_rows} rows, but the matrix has {n_axis} {axis}")]
    TableLength {
        /// The axis, `cells` or `features`.
        axis: String,
        /// Rows in the table.
        n_rows: u64,
        /// Length of the matrix axis.
        n_axis: u64,
    },
    /// CP-E120: An input file given to convert has a format or an encoding cytoplex does not import.
    #[error("CP-E120: cannot import '{path}': {problem}")]
    UnsupportedInput {
        /// The input path, or the member inside it.
        path: String,
        /// What is not supported.
        problem: String,
        /// What would be imported, and how to get there.
        accepted: String,
    },
    /// CP-E121: An input file given to convert holds a value or a structure that breaks its own format or cannot be stored.
    #[error("CP-E121: invalid input '{path}' at {location}: {problem}")]
    InvalidInput {
        /// The input path, or the member inside it.
        path: String,
        /// Where in the input: row, column, line or entry.
        location: String,
        /// What is wrong.
        problem: String,
        /// How to fix it.
        advice: String,
    },
    /// CP-E122: A store's schema.json is missing, is not JSON, or breaks format.md section 8.
    #[error("CP-E122: schema.json of the store at '{store}' is invalid: {problem}")]
    CorruptSchema {
        /// The store path.
        store: String,
        /// What is wrong, with the line and column of the key.
        problem: String,
    },
    /// CP-E123: An export's target path already exists (sink_h5ad, task 2.7).
    #[error("CP-E123: cannot write '{path}': {problem}")]
    OutputExists {
        /// The target path.
        path: String,
        /// What is there.
        problem: String,
    },
    /// CP-E124: A store holds a name or value the export format cannot hold (sink_h5ad, task 2.7).
    #[error("CP-E124: cannot export {location} to '{path}': {problem}")]
    UnsupportedExport {
        /// What cannot be exported: column, layer or value.
        location: String,
        /// The target path.
        path: String,
        /// Why the format cannot hold it.
        problem: String,
        /// How to fix it.
        advice: String,
    },
    /// CP-E125: A remote store URL or one of its storage options cannot be used to open an object store (task 2.8).
    #[error("CP-E125: cannot open remote store '{url}': {problem}")]
    InvalidRemoteStore {
        /// The store URL, with any password removed.
        url: String,
        /// What is wrong with the URL or the options.
        problem: String,
        /// How to fix it.
        advice: String,
    },
    /// CP-E126: A stored embedding or graph breaks the store format (format.md sections 6 and 7), or disagrees with schema.json.
    #[error("CP-E126: {kind} '{name}' is corrupt: {problem}")]
    CorruptMember {
        /// `embedding` or `graph`.
        kind: String,
        /// The member being read.
        name: String,
        /// The invariant that fails and where.
        problem: String,
    },
    /// CP-E127: A store or .h5ad file was changed on disk after a plan scanned it.
    #[error("CP-E127: '{store}' changed since it was scanned: {problem}")]
    StoreChanged {
        /// The path of the store or .h5ad file.
        store: String,
        /// What differs from the scan's snapshot.
        problem: String,
    },
    /// CP-E128: The groups of an aggregate step cannot become the cells of the aggregated atlas.
    #[error("CP-E128: aggregate(by='{by}') cannot make its groups into cells: {problem}")]
    AggregateGroups {
        /// The cell column grouped by.
        by: String,
        /// Which group, and why it cannot be a cell.
        problem: String,
    },
    /// CP-E129: The samples of a pseudobulk test cannot be fitted (found when the plan runs).
    #[error("CP-E129: differential_expression(condition='{condition}') cannot fit its samples: {problem}")]
    PseudobulkSamples {
        /// The cell column holding each sample's condition.
        condition: String,
        /// What in the samples or counts prevents the fit.
        problem: String,
        /// How to change the samples or arguments.
        fix: String,
    },
    /// CP-E130: Two groups of a multi-column aggregate step have one name (their values joined with `_`).
    #[error("CP-E130: aggregate(by=[{by}]) names two groups '{name}': the values ({first}) and ({second}) both join to it with '_'")]
    AggregateGroupNames {
        /// The cell columns grouped by, quoted and joined with `, `.
        by: String,
        /// The name both groups would take.
        name: String,
        /// The first group's values, in `by` order.
        first: String,
        /// The second group's values, in `by` order.
        second: String,
    },
    /// CP-E131: A store with modalities is given where a store with one matrix is needed (format.md section 2.2).
    #[error("CP-E131: the store at '{store}' keeps its data in modalities ({}), so there is no single matrix to read", quoted_list(.modalities))]
    MultimodalStore {
        /// The store path.
        store: String,
        /// Its modalities, in the store's order.
        modalities: Vec<String>,
        /// The first one.
        modality: String,
        /// The path of the first one, a complete store.
        folder: String,
    },
    /// CP-E132: A store with modalities has none of the name asked for.
    #[error("CP-E132: no modality named '{name}' in the store at '{store}'; it has {}", quoted_list(.modalities))]
    UnknownModality {
        /// The name asked for.
        name: String,
        /// The store path.
        store: String,
        /// Its modalities, in the store's order.
        modalities: Vec<String>,
    },
    /// CP-E133: The joint level of a store with modalities is written in a form that has no place for them.
    #[error("CP-E133: {method} cannot write a plan on the store at '{store}': its modalities ({}) would be left out", quoted_list(.modalities))]
    ModalitiesLeftOut {
        /// The method that writes.
        method: String,
        /// The store path.
        store: String,
        /// Its modalities, in the store's order.
        modalities: Vec<String>,
        /// The first one.
        modality: String,
    },
    /// CP-E134: A plan that changed the cells of the joint level is written, whose modalities still have all of theirs.
    #[error("CP-E134: sink_zarr and sink_h5mu cannot write this plan on the store at '{store}': {step} changed its cells, which its modalities ({}) would not follow", quoted_list(.modalities))]
    ModalitiesKeepCells {
        /// The store path.
        store: String,
        /// The first step that changed the cells.
        step: String,
        /// The store's modalities, in its order.
        modalities: Vec<String>,
        /// The first one.
        modality: String,
    },
    /// CP-E135: A plan with one matrix is written in a form for several modalities.
    #[error("CP-E135: {method} writes a store with modalities, and the plan on '{store}' has one matrix")]
    NoModalities {
        /// The method that writes.
        method: String,
        /// The path of the store or file scanned.
        store: String,
    },
    /// CP-E136: The samples of a differential abundance test cannot be compared (found when the plan runs).
    #[error("CP-E136: differential_abundance(condition='{condition}') cannot compare its samples: {problem}")]
    AbundanceSamples {
        /// The cell column holding the condition of each cell's sample.
        condition: String,
        /// What in the samples, groups or covariates prevents the test.
        problem: String,
        /// How to change the samples or arguments.
        fix: String,
    },
    /// CP-E137: The cells of a test along a numeric column cannot be fitted (found when the plan runs).
    #[error("CP-E137: differential_expression_along(column='{column}') cannot fit its cells: {problem}")]
    TrendCells {
        /// The numeric cell column.
        column: String,
        /// What in the cells prevents the fit.
        problem: String,
        /// How to change the cells or arguments.
        fix: String,
    },
    /// CP-E201: A name matches more than one thing on its axis.
    #[error("CP-E201: ambiguous name '{name}': it matches {}", quoted_list(.candidates))]
    AmbiguousName {
        /// The name as written to col(...).
        name: String,
        /// The full names it matches (docs/col_names.md), each followed by its kind when two are written alike.
        candidates: Vec<String>,
    },
    /// CP-E202: A cell expression and a feature expression are combined.
    #[error("CP-E202: '{operation}' mixes a cell expression ({cell_expression}) with a feature expression ({feature_expression})")]
    MixedAxes {
        /// The operator or method that combined them.
        operation: String,
        /// The cell expression.
        cell_expression: String,
        /// The feature expression.
        feature_expression: String,
    },
    /// CP-E203: A feature removed by a filter is read later in the plan.
    #[error("CP-E203: feature '{feature}' was removed by '{removed_by}' earlier in the plan")]
    RemovedFeature {
        /// The feature that was read.
        feature: String,
        /// The plan node that removed it.
        removed_by: String,
    },
    /// CP-E204: A gene symbol matches more than one feature ID.
    #[error("CP-E204: symbol '{symbol}' matches more than one feature: {}", quoted_list(.feature_ids))]
    AmbiguousSymbol {
        /// The symbol as written.
        symbol: String,
        /// The feature IDs that carry this symbol.
        feature_ids: Vec<String>,
    },
    /// CP-E205: An expression operation is given an operand of a dtype or type it does not accept.
    #[error("CP-E205: '{operation}' needs {accepted}, got {got}: {operand}")]
    ExpressionOperand {
        /// The operator or method, such as `+`, `&` or `str.starts_with`.
        operation: String,
        /// What the operation accepts.
        accepted: String,
        /// What it was given.
        got: String,
        /// The operand, written as code.
        operand: String,
    },
    /// CP-E206: An expression is used where Python needs True or False.
    #[error("CP-E206: the truth value of an expression is ambiguous: {expression}")]
    ExpressionTruthValue {
        /// The expression, written as code.
        expression: String,
    },
    /// CP-E207: An expression tree is deeper than cytoplex builds.
    #[error("CP-E207: '{operation}' would make an expression {depth} levels deep; the limit is {limit}")]
    ExpressionDepth {
        /// The operator or method that would exceed the limit.
        operation: String,
        /// The depth the result would have.
        depth: u64,
        /// The deepest expression cytoplex builds.
        limit: u64,
    },
    /// CP-E208: A name given to col(...) cannot name anything.
    #[error("CP-E208: invalid name '{name}' in col(...): {problem}")]
    ColNameSyntax {
        /// The name as written.
        name: String,
        /// What is wrong with it.
        problem: String,
    },
    /// CP-E209: An embedding component is not a non-negative int.
    #[error("CP-E209: '{constructor}' needs a non-negative int component (0-based), got {got}: {component}")]
    EmbeddingComponent {
        /// The constructor called.
        constructor: String,
        /// The embedding name passed.
        name: String,
        /// What the component was.
        got: String,
        /// The component, written as code.
        component: String,
    },
    /// CP-E210: A name does not match any column, feature, cell or embedding component of the plan.
    #[error("CP-E210: unknown {kind} '{name}' in {expression}: {problem}{}", did_you_mean(.suggestions))]
    UnknownName {
        /// What the name should name: `cell column`, `feature column`, `feature`, `gene symbol`, `cell`, `cell embedding`, `feature embedding`, `embedding component`, or `name` for a name given to col(...), which can be any of them.
        kind: String,
        /// The name as written.
        name: String,
        /// The expression it was written in, as code.
        expression: String,
        /// Why nothing matches.
        problem: String,
        /// Up to three names of the same kind closest to `name` (Jaro-Winkler, task 8.2), best first, written as `name` was; a gene symbol offered for a feature ID or a col(...) name reads `CD3E (gene symbol)`. Empty when none is close.
        suggestions: Box<[String]>,
    },
    /// CP-E211: A feature or cell is read from the default layer, but no step of the plan sets one.
    #[error("CP-E211: {expression} reads the default layer, but no step of the plan sets one")]
    NoDefaultLayer {
        /// The expression that reads it, as code.
        expression: String,
        /// The store's layers.
        layers: Vec<String>,
    },
    /// CP-E212: An expression is compared with None, which is not a test for missing values.
    #[error("CP-E212: '{operation}' with None does not test for missing values: {expression}")]
    NullComparison {
        /// The comparison, `==` or `!=`.
        operation: String,
        /// The comparison as written, as code.
        expression: String,
        /// The null test to write instead, as code.
        suggestion: String,
    },
    /// CP-E213: `.recompute()` is called on an expression that is not a plain column read.
    #[error("CP-E213: '.recompute()' needs a plain column read such as {example}, got {expression}")]
    RecomputeOperand {
        /// The expression it was called on, as code.
        expression: String,
        /// A plain column read of the same axis, as code.
        example: String,
    },
    /// CP-E214: An argument that picks how a name is looked up is given a value it does not accept.
    #[error("CP-E214: {function}(..., {parameter}={value}) is not accepted")]
    InvalidChoice {
        /// The function or method called.
        function: String,
        /// The argument name.
        parameter: String,
        /// The value given, as code.
        value: String,
        /// The values it accepts; of more than 5 groups of a column, the first 5 and '...'.
        accepted: Vec<String>,
    },
    /// CP-E215: A plan method is given an argument value outside what it accepts.
    #[error("CP-E215: {function}(..., {parameter}={value}) is invalid: {problem}")]
    InvalidArgument {
        /// The plan method called.
        function: String,
        /// The argument name.
        parameter: String,
        /// The value given, as code.
        value: String,
        /// What is wrong with it.
        problem: String,
        /// What the argument accepts.
        accepted: String,
    },
    /// CP-E216: A plan that ends in a sink is extended with another step.
    #[error("CP-E216: '{method}' cannot follow '{sink}': a plan ends at its sink")]
    PlanEnded {
        /// The plan method called.
        method: String,
        /// The sink that ends the plan.
        sink: String,
    },
    /// CP-E217: Text given to from_json is not a plan JSON, or breaks its format.
    #[error("CP-E217: the plan JSON is invalid at {location}: {problem}")]
    InvalidPlanJson {
        /// Where: the line and column, or the node and expression entry.
        location: String,
        /// What is wrong there.
        problem: String,
    },
    /// CP-E218: A plan JSON has a version this cytoplex does not read.
    #[error("CP-E218: the plan JSON has version {found}, but this cytoplex reads only version {supported}")]
    PlanJsonVersion {
        /// The version in the text.
        found: u64,
        /// The version this cytoplex reads and writes.
        supported: u64,
    },
    /// CP-E219: peek() is called on a plan whose cell table cannot be read from metadata alone.
    #[error("CP-E219: peek() reads metadata only, but this plan's cell table needs '{member}', which '{step}' reads")]
    PeekNeedsData {
        /// The plan method whose step reads data.
        step: String,
        /// What it reads, as kind:name.
        member: String,
    },
    /// CP-E220: A step called without into= would write its default name, which the plan already has.
    #[error("CP-E220: {method}() without into= writes the {kind} '{name}', but the plan already has a {kind} '{existing}'")]
    DefaultNameTaken {
        /// The plan method called without into=.
        method: String,
        /// What the step writes: layer, embedding or cell column.
        kind: String,
        /// The default name the step would write.
        name: String,
        /// The plan's member of that name (compared ignoring case).
        existing: String,
    },
    /// CP-E221: Atlas.shape is read after a filter, when only an upper bound of a size is known.
    #[error("CP-E221: shape reads no data, but this plan filters its {axis}, so only an upper bound of {bound} {axis} is known before it runs")]
    SizeNeedsRun {
        /// The axis whose size is not known: cells or features.
        axis: String,
        /// The upper bound the plan knows.
        bound: u64,
        /// The method that counts them.
        counter: String,
    },
    /// CP-E222: A name given to col(...) means something on the cells and on the features.
    #[error("CP-E222: '{name}' in {operation}() names something on both axes: {cell_match} and {feature_match}")]
    NameOnBothAxes {
        /// The name as written to col(...).
        name: String,
        /// The method the expression is given to.
        operation: String,
        /// What the name means on the cells, as code.
        cell_match: String,
        /// What the name means on the features, as code.
        feature_match: String,
    },
    /// CP-E223: The axis= argument does not fit the axis of the expression.
    #[error("CP-E223: {operation}(..., axis='{axis}') does not fit {expression}, an expression of the {expected}")]
    AxisMismatch {
        /// The method called.
        operation: String,
        /// The axis given: cells or features.
        axis: String,
        /// The expression, as code.
        expression: String,
        /// The expression's axis: cells or features.
        expected: String,
    },
    /// CP-E224: An atlas has too few of the features the reference's PCA uses (transfer_labels).
    #[error("CP-E224: the atlas has {found} of the {features} features the PCA of the reference '{reference}' uses, fewer than min_overlap={min_overlap} asks for; missing: {missing}")]
    ReferenceOverlap {
        /// The path of the reference store.
        reference: String,
        /// The reference's PCA features that the atlas has.
        found: u64,
        /// The features the reference's PCA uses: those with a loading other than 0.
        features: u64,
        /// The least share accepted.
        min_overlap: String,
        /// The first missing features, quoted.
        missing: String,
    },
    /// CP-E225: New cells cannot be projected into a reference store's PCA (transfer_labels).
    #[error("CP-E225: transfer_labels cannot project cells into the reference '{reference}': {problem}")]
    ReferenceUnusable {
        /// The path of the reference store.
        reference: String,
        /// What is missing in the reference, or does not fit the new cells.
        problem: String,
        /// How to change the reference or the plan.
        fix: String,
    },
    /// CP-E301: A derived column is read after an upstream step changed its inputs.
    #[error("CP-E301: column '{column}' was computed before '{changed_by}' changed its inputs")]
    StaleColumn {
        /// The derived column.
        column: String,
        /// The plan node that changed its inputs.
        changed_by: String,
    },
    /// CP-E302: A column without lineage is asked to be recomputed.
    #[error("CP-E302: {expression} asks to recompute {kind} '{column}', but the store records no lineage for it")]
    NoLineage {
        /// The expression, as code.
        expression: String,
        /// `cell column` or `feature column`.
        kind: String,
        /// The column.
        column: String,
    },
    /// CP-E303: A column with lineage is asked to be recomputed, but the store does not hold the plan that computed it.
    #[error("CP-E303: {expression} asks to recompute {kind} '{column}', but {problem}")]
    NoRecipe {
        /// The expression, as code.
        expression: String,
        /// `cell column` or `feature column`.
        kind: String,
        /// The column.
        column: String,
        /// Why the recipe is missing.
        problem: String,
    },
    /// CP-E304: A store's provenance is asked for the plan that wrote it, but the store holds no such plan.
    #[error("CP-E304: provenance() cannot rebuild the plan that wrote store '{store}': {problem}")]
    NoProvenancePlan {
        /// The store's path.
        store: String,
        /// Why there is no plan.
        problem: String,
    },
    /// CP-E401: A plan needs more memory than its limit, even with the smallest blocks.
    #[error("CP-E401: the plan needs at least {required_bytes} bytes but memory_limit is {limit_bytes} bytes")]
    MemoryLimit {
        /// The smallest peak memory the plan can run in, in bytes.
        required_bytes: u64,
        /// The memory limit given, in bytes.
        limit_bytes: u64,
    },
    /// CP-E402: A dense array is larger than the max_bytes its caller accepts (R8), or cannot be allocated.
    #[error("CP-E402: '{method}' cannot allocate a dense {n_rows} x {n_columns} array of {required_bytes} bytes: {problem}")]
    DenseTooLarge {
        /// The terminal called, as Class.method.
        method: String,
        /// Rows of the dense array.
        n_rows: u64,
        /// Columns of the dense array.
        n_columns: u64,
        /// Bytes of the dense array.
        required_bytes: u64,
        /// Why: max_bytes is smaller, or the system has no memory for it.
        problem: String,
    },
    /// CP-E501: The requested device has no kernel for an operation.
    #[error("CP-E501: no {device} kernel for '{operation}'")]
    MissingKernel {
        /// The operation without a kernel.
        operation: String,
        /// The device requested.
        device: String,
    },
    /// CP-E502: The CPU executor cannot start the threads it was asked for.
    #[error("CP-E502: could not start {threads} executor threads: {problem}")]
    ThreadStart {
        /// The number of threads asked for.
        threads: u64,
        /// What the operating system said.
        problem: String,
    },
    /// CP-E503: A run was cancelled before it finished.
    #[error("CP-E503: the run was cancelled after {done} of {total} cell rows were streamed")]
    Cancelled {
        /// Cell rows streamed before the cancel, summed over the run's passes.
        done: u64,
        /// Cell rows the whole run streams, summed over its passes.
        total: u64,
    },
    /// CP-E504: The device a plan asks for is not on this machine, or not in this build.
    #[error("CP-E504: the plan asks for device '{device}', but {problem} (found: {found})")]
    DeviceNotFound {
        /// The device asked for with on(device=...).
        device: String,
        /// Why it is missing: no such GPU or driver, or a build without its feature.
        problem: String,
        /// The devices found, as explain() names them.
        found: String,
    },
    /// CP-E505: A GPU kernel or a copy to or from the GPU failed while a plan ran.
    #[error("CP-E505: the {device} kernel for '{operation}' failed: {problem}")]
    DeviceFailure {
        /// The device the step ran on, as explain() names it.
        device: String,
        /// The plan method whose kernel failed.
        operation: String,
        /// What the GPU runtime said.
        problem: String,
    },
    /// CP-E601: A documented method is called before the task that implements it is done.
    #[error("CP-E601: '{method}' is not implemented yet: it arrives with task {task} of the implementation plan")]
    NotImplementedYet {
        /// The method called, as Class.method.
        method: String,
        /// The task of the implementation plan that implements it.
        task: String,
    },
    /// CP-E701: A name asked of `Atlas.pl` is not a plot of an atlas.
    #[error("CP-E701: atlas.pl has no plot '{name}': {problem}{}", did_you_mean(.suggestions))]
    PlotNotFound {
        /// The name asked for.
        name: String,
        /// Why it is not one.
        problem: String,
        /// Up to three plots whose names are closest to `name`, best first; empty when none is close.
        suggestions: Box<[String]>,
        /// What to call instead.
        solution: String,
    },
    /// CP-E702: An optional package is older than this cytoplex needs.
    #[error("CP-E702: {feature} needs {package} {least} or later, and {version} is installed")]
    PackageVersion {
        /// What needs the package.
        feature: String,
        /// The package.
        package: String,
        /// The first version that works.
        least: String,
        /// The version installed.
        version: String,
    },
}

impl CytoplexError {
    /// Every registered code, in `errors.toml` order.
    pub const CODES: [&'static str; 76] = [
        "CP-E101",
        "CP-E102",
        "CP-E103",
        "CP-E104",
        "CP-E105",
        "CP-E106",
        "CP-E107",
        "CP-E108",
        "CP-E109",
        "CP-E110",
        "CP-E111",
        "CP-E112",
        "CP-E113",
        "CP-E114",
        "CP-E115",
        "CP-E116",
        "CP-E117",
        "CP-E118",
        "CP-E119",
        "CP-E120",
        "CP-E121",
        "CP-E122",
        "CP-E123",
        "CP-E124",
        "CP-E125",
        "CP-E126",
        "CP-E127",
        "CP-E128",
        "CP-E129",
        "CP-E130",
        "CP-E131",
        "CP-E132",
        "CP-E133",
        "CP-E134",
        "CP-E135",
        "CP-E136",
        "CP-E137",
        "CP-E201",
        "CP-E202",
        "CP-E203",
        "CP-E204",
        "CP-E205",
        "CP-E206",
        "CP-E207",
        "CP-E208",
        "CP-E209",
        "CP-E210",
        "CP-E211",
        "CP-E212",
        "CP-E213",
        "CP-E214",
        "CP-E215",
        "CP-E216",
        "CP-E217",
        "CP-E218",
        "CP-E219",
        "CP-E220",
        "CP-E221",
        "CP-E222",
        "CP-E223",
        "CP-E224",
        "CP-E225",
        "CP-E301",
        "CP-E302",
        "CP-E303",
        "CP-E304",
        "CP-E401",
        "CP-E402",
        "CP-E501",
        "CP-E502",
        "CP-E503",
        "CP-E504",
        "CP-E505",
        "CP-E601",
        "CP-E701",
        "CP-E702",
    ];

    /// The stable `CP-Exxx` code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::DuplicateIds { .. } => "CP-E101",
            Self::InvalidMemberName { .. } => "CP-E102",
            Self::MemberExists { .. } => "CP-E103",
            Self::InvalidParameter { .. } => "CP-E104",
            Self::LimitExceeded { .. } => "CP-E105",
            Self::InvalidSparseMatrix { .. } => "CP-E106",
            Self::CorruptLayer { .. } => "CP-E107",
            Self::LayerDtype { .. } => "CP-E108",
            Self::MissingMember { .. } => "CP-E109",
            Self::StoreIo { .. } => "CP-E110",
            Self::InvalidIds { .. } => "CP-E111",
            Self::InvalidTableColumn { .. } => "CP-E112",
            Self::CorruptTable { .. } => "CP-E113",
            Self::InvalidSelection { .. } => "CP-E114",
            Self::UnsupportedFormatVersion { .. } => "CP-E115",
            Self::NotAStore { .. } => "CP-E116",
            Self::InvalidCellBlock { .. } => "CP-E117",
            Self::StoreExists { .. } => "CP-E118",
            Self::TableLength { .. } => "CP-E119",
            Self::UnsupportedInput { .. } => "CP-E120",
            Self::InvalidInput { .. } => "CP-E121",
            Self::CorruptSchema { .. } => "CP-E122",
            Self::OutputExists { .. } => "CP-E123",
            Self::UnsupportedExport { .. } => "CP-E124",
            Self::InvalidRemoteStore { .. } => "CP-E125",
            Self::CorruptMember { .. } => "CP-E126",
            Self::StoreChanged { .. } => "CP-E127",
            Self::AggregateGroups { .. } => "CP-E128",
            Self::PseudobulkSamples { .. } => "CP-E129",
            Self::AggregateGroupNames { .. } => "CP-E130",
            Self::MultimodalStore { .. } => "CP-E131",
            Self::UnknownModality { .. } => "CP-E132",
            Self::ModalitiesLeftOut { .. } => "CP-E133",
            Self::ModalitiesKeepCells { .. } => "CP-E134",
            Self::NoModalities { .. } => "CP-E135",
            Self::AbundanceSamples { .. } => "CP-E136",
            Self::TrendCells { .. } => "CP-E137",
            Self::AmbiguousName { .. } => "CP-E201",
            Self::MixedAxes { .. } => "CP-E202",
            Self::RemovedFeature { .. } => "CP-E203",
            Self::AmbiguousSymbol { .. } => "CP-E204",
            Self::ExpressionOperand { .. } => "CP-E205",
            Self::ExpressionTruthValue { .. } => "CP-E206",
            Self::ExpressionDepth { .. } => "CP-E207",
            Self::ColNameSyntax { .. } => "CP-E208",
            Self::EmbeddingComponent { .. } => "CP-E209",
            Self::UnknownName { .. } => "CP-E210",
            Self::NoDefaultLayer { .. } => "CP-E211",
            Self::NullComparison { .. } => "CP-E212",
            Self::RecomputeOperand { .. } => "CP-E213",
            Self::InvalidChoice { .. } => "CP-E214",
            Self::InvalidArgument { .. } => "CP-E215",
            Self::PlanEnded { .. } => "CP-E216",
            Self::InvalidPlanJson { .. } => "CP-E217",
            Self::PlanJsonVersion { .. } => "CP-E218",
            Self::PeekNeedsData { .. } => "CP-E219",
            Self::DefaultNameTaken { .. } => "CP-E220",
            Self::SizeNeedsRun { .. } => "CP-E221",
            Self::NameOnBothAxes { .. } => "CP-E222",
            Self::AxisMismatch { .. } => "CP-E223",
            Self::ReferenceOverlap { .. } => "CP-E224",
            Self::ReferenceUnusable { .. } => "CP-E225",
            Self::StaleColumn { .. } => "CP-E301",
            Self::NoLineage { .. } => "CP-E302",
            Self::NoRecipe { .. } => "CP-E303",
            Self::NoProvenancePlan { .. } => "CP-E304",
            Self::MemoryLimit { .. } => "CP-E401",
            Self::DenseTooLarge { .. } => "CP-E402",
            Self::MissingKernel { .. } => "CP-E501",
            Self::ThreadStart { .. } => "CP-E502",
            Self::Cancelled { .. } => "CP-E503",
            Self::DeviceNotFound { .. } => "CP-E504",
            Self::DeviceFailure { .. } => "CP-E505",
            Self::NotImplementedYet { .. } => "CP-E601",
            Self::PlotNotFound { .. } => "CP-E701",
            Self::PackageVersion { .. } => "CP-E702",
        }
    }

    /// The `cytoplex.errors` class this error converts to in Python.
    pub fn python_class(&self) -> &'static str {
        match self {
            Self::DuplicateIds { .. } => "DuplicateIdError",
            Self::InvalidMemberName { .. } => "StoreInputError",
            Self::MemberExists { .. } => "StoreInputError",
            Self::InvalidParameter { .. } => "StoreInputError",
            Self::LimitExceeded { .. } => "StoreInputError",
            Self::InvalidSparseMatrix { .. } => "StoreInputError",
            Self::CorruptLayer { .. } => "CorruptStoreError",
            Self::LayerDtype { .. } => "LayerDtypeError",
            Self::MissingMember { .. } => "MissingMemberError",
            Self::StoreIo { .. } => "StoreIOError",
            Self::InvalidIds { .. } => "StoreInputError",
            Self::InvalidTableColumn { .. } => "StoreInputError",
            Self::CorruptTable { .. } => "CorruptStoreError",
            Self::InvalidSelection { .. } => "StoreInputError",
            Self::UnsupportedFormatVersion { .. } => "FormatVersionError",
            Self::NotAStore { .. } => "CorruptStoreError",
            Self::InvalidCellBlock { .. } => "StoreInputError",
            Self::StoreExists { .. } => "StoreInputError",
            Self::TableLength { .. } => "StoreInputError",
            Self::UnsupportedInput { .. } => "InputFileError",
            Self::InvalidInput { .. } => "InputFileError",
            Self::CorruptSchema { .. } => "CorruptStoreError",
            Self::OutputExists { .. } => "StoreInputError",
            Self::UnsupportedExport { .. } => "StoreInputError",
            Self::InvalidRemoteStore { .. } => "StoreInputError",
            Self::CorruptMember { .. } => "CorruptStoreError",
            Self::StoreChanged { .. } => "CorruptStoreError",
            Self::AggregateGroups { .. } => "StoreInputError",
            Self::PseudobulkSamples { .. } => "PlanError",
            Self::AggregateGroupNames { .. } => "DuplicateIdError",
            Self::MultimodalStore { .. } => "StoreInputError",
            Self::UnknownModality { .. } => "MissingMemberError",
            Self::ModalitiesLeftOut { .. } => "PlanError",
            Self::ModalitiesKeepCells { .. } => "PlanError",
            Self::NoModalities { .. } => "PlanError",
            Self::AbundanceSamples { .. } => "PlanError",
            Self::TrendCells { .. } => "PlanError",
            Self::AmbiguousName { .. } => "ResolutionError",
            Self::MixedAxes { .. } => "AxisError",
            Self::RemovedFeature { .. } => "RemovedFeatureError",
            Self::AmbiguousSymbol { .. } => "ResolutionError",
            Self::ExpressionOperand { .. } => "ExpressionError",
            Self::ExpressionTruthValue { .. } => "ExpressionError",
            Self::ExpressionDepth { .. } => "ExpressionError",
            Self::ColNameSyntax { .. } => "ResolutionError",
            Self::EmbeddingComponent { .. } => "ExpressionError",
            Self::UnknownName { .. } => "ResolutionError",
            Self::NoDefaultLayer { .. } => "ResolutionError",
            Self::NullComparison { .. } => "ExpressionError",
            Self::RecomputeOperand { .. } => "ExpressionError",
            Self::InvalidChoice { .. } => "ResolutionError",
            Self::InvalidArgument { .. } => "PlanError",
            Self::PlanEnded { .. } => "PlanError",
            Self::InvalidPlanJson { .. } => "PlanError",
            Self::PlanJsonVersion { .. } => "PlanError",
            Self::PeekNeedsData { .. } => "PlanError",
            Self::DefaultNameTaken { .. } => "PlanError",
            Self::SizeNeedsRun { .. } => "PlanError",
            Self::NameOnBothAxes { .. } => "ResolutionError",
            Self::AxisMismatch { .. } => "AxisError",
            Self::ReferenceOverlap { .. } => "PlanError",
            Self::ReferenceUnusable { .. } => "PlanError",
            Self::StaleColumn { .. } => "StaleColumnError",
            Self::NoLineage { .. } => "LineageError",
            Self::NoRecipe { .. } => "LineageError",
            Self::NoProvenancePlan { .. } => "LineageError",
            Self::MemoryLimit { .. } => "MemoryLimitError",
            Self::DenseTooLarge { .. } => "MemoryLimitError",
            Self::MissingKernel { .. } => "DeviceError",
            Self::ThreadStart { .. } => "DeviceError",
            Self::Cancelled { .. } => "RunCancelledError",
            Self::DeviceNotFound { .. } => "DeviceError",
            Self::DeviceFailure { .. } => "DeviceError",
            Self::NotImplementedYet { .. } => "NotImplementedYetError",
            Self::PlotNotFound { .. } => "PlotNotFoundError",
            Self::PackageVersion { .. } => "PackageVersionError",
        }
    }

    /// The link to this code's documentation.
    pub fn docs_url(&self) -> &'static str {
        match self {
            Self::DuplicateIds { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e101"
            }
            Self::InvalidMemberName { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e102"
            }
            Self::MemberExists { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e103"
            }
            Self::InvalidParameter { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e104"
            }
            Self::LimitExceeded { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e105"
            }
            Self::InvalidSparseMatrix { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e106"
            }
            Self::CorruptLayer { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e107"
            }
            Self::LayerDtype { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e108"
            }
            Self::MissingMember { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e109"
            }
            Self::StoreIo { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e110"
            }
            Self::InvalidIds { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e111"
            }
            Self::InvalidTableColumn { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e112"
            }
            Self::CorruptTable { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e113"
            }
            Self::InvalidSelection { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e114"
            }
            Self::UnsupportedFormatVersion { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e115"
            }
            Self::NotAStore { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e116"
            }
            Self::InvalidCellBlock { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e117"
            }
            Self::StoreExists { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e118"
            }
            Self::TableLength { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e119"
            }
            Self::UnsupportedInput { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e120"
            }
            Self::InvalidInput { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e121"
            }
            Self::CorruptSchema { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e122"
            }
            Self::OutputExists { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e123"
            }
            Self::UnsupportedExport { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e124"
            }
            Self::InvalidRemoteStore { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e125"
            }
            Self::CorruptMember { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e126"
            }
            Self::StoreChanged { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e127"
            }
            Self::AggregateGroups { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e128"
            }
            Self::PseudobulkSamples { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e129"
            }
            Self::AggregateGroupNames { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e130"
            }
            Self::MultimodalStore { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e131"
            }
            Self::UnknownModality { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e132"
            }
            Self::ModalitiesLeftOut { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e133"
            }
            Self::ModalitiesKeepCells { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e134"
            }
            Self::NoModalities { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e135"
            }
            Self::AbundanceSamples { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e136"
            }
            Self::TrendCells { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e137"
            }
            Self::AmbiguousName { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e201"
            }
            Self::MixedAxes { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e202"
            }
            Self::RemovedFeature { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e203"
            }
            Self::AmbiguousSymbol { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e204"
            }
            Self::ExpressionOperand { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e205"
            }
            Self::ExpressionTruthValue { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e206"
            }
            Self::ExpressionDepth { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e207"
            }
            Self::ColNameSyntax { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e208"
            }
            Self::EmbeddingComponent { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e209"
            }
            Self::UnknownName { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e210"
            }
            Self::NoDefaultLayer { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e211"
            }
            Self::NullComparison { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e212"
            }
            Self::RecomputeOperand { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e213"
            }
            Self::InvalidChoice { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e214"
            }
            Self::InvalidArgument { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e215"
            }
            Self::PlanEnded { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e216"
            }
            Self::InvalidPlanJson { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e217"
            }
            Self::PlanJsonVersion { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e218"
            }
            Self::PeekNeedsData { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e219"
            }
            Self::DefaultNameTaken { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e220"
            }
            Self::SizeNeedsRun { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e221"
            }
            Self::NameOnBothAxes { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e222"
            }
            Self::AxisMismatch { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e223"
            }
            Self::ReferenceOverlap { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e224"
            }
            Self::ReferenceUnusable { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e225"
            }
            Self::StaleColumn { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e301"
            }
            Self::NoLineage { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e302"
            }
            Self::NoRecipe { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e303"
            }
            Self::NoProvenancePlan { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e304"
            }
            Self::MemoryLimit { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e401"
            }
            Self::DenseTooLarge { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e402"
            }
            Self::MissingKernel { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e501"
            }
            Self::ThreadStart { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e502"
            }
            Self::Cancelled { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e503"
            }
            Self::DeviceNotFound { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e504"
            }
            Self::DeviceFailure { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e505"
            }
            Self::NotImplementedYet { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e601"
            }
            Self::PlotNotFound { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e701"
            }
            Self::PackageVersion { .. } => {
                "https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e702"
            }
        }
    }

    /// How to fix the error, with its fields filled in.
    pub fn hint(&self) -> String {
        match self {
            Self::DuplicateIds { axis, .. } => {
                format!("IDs on the {axis} axis must be unique (exact byte comparison); drop or rename the duplicates before writing, or import with on_duplicate_ids='suffix' to make them unique")
            }
            Self::InvalidMemberName { .. } => {
                String::from("use 1 to 64 characters from A-Z a-z 0-9 _ . - that do not start with . or __, do not end with . and are neither zarr.json nor a Windows device name such as CON")
            }
            Self::MemberExists { .. } => {
                String::from("choose another name (for X of an AnnData or .h5ad file, with layer=); names are compared case-insensitively because macOS and Windows file systems are")
            }
            Self::InvalidParameter { parameter, accepted, .. } => {
                format!("{parameter} must be {accepted}")
            }
            Self::LimitExceeded { advice, .. } => {
                format!("{advice} to stay within the limits of format.md section 4.5")
            }
            Self::InvalidSparseMatrix { .. } => {
                String::from("pass CSR with indptr of length n_cells + 1 starting at 0 and non-decreasing, and sorted, unique feature indices below n_features in each row (format.md section 4.3)")
            }
            Self::CorruptLayer { .. } => {
                String::from("the store breaks docs/format.md section 4; rewrite the layer with cytoplex, or report a bug if cytoplex wrote it")
            }
            Self::LayerDtype { layer, stored, .. } => {
                format!("read layer '{layer}' as {stored}")
            }
            Self::MissingMember { .. } => {
                String::from("check the name against the store's schema; names are case-sensitive when read")
            }
            Self::StoreIo { .. } => {
                String::from("check that the path exists, that you may read and write it, and that the disk is not full")
            }
            Self::InvalidIds { axis, .. } => {
                format!("every {axis} ID must be a non-null, non-empty string; fill or drop those rows before writing")
            }
            Self::InvalidTableColumn { accepted, .. } => {
                format!("{accepted} (format.md section 5)")
            }
            Self::CorruptTable { .. } => {
                String::from("the store breaks docs/format.md section 5; rewrite the table with cytoplex, or report a bug if cytoplex wrote it")
            }
            Self::InvalidSelection { axis, n_axis, .. } => {
                format!("select {axis} by sorted, unique table positions below {n_axis}; the plan canonicalises other orders and repeats (format.md section 4.8)")
            }
            Self::UnsupportedFormatVersion { .. } => {
                String::from("open the store with the cytoplex version that wrote it, or rewrite it with this one")
            }
            Self::NotAStore { .. } => {
                String::from("check the path; a cytoplex store has a root zarr.json with attributes.cytoplex.format_version, written last, so an interrupted write leaves none. scan also reads .h5ad files and the .zarr folders anndata >= 0.8 writes (their root has encoding-type 'anndata')")
            }
            Self::InvalidCellBlock { .. } => {
                String::from("build CellBlocks with indptr starting at 0, non-decreasing and ending at nnz, and sorted, unique feature positions below n_features in each row; a store writer also needs one block per layer, in layer order, over all features of the store, with the layer's dtype and the same rows in every layer")
            }
            Self::StoreExists { .. } => {
                String::from("choose another path, remove the existing one first, or write with overwrite=True to replace an existing cytoplex store that is not an input (it is replaced only after the new store is complete)")
            }
            Self::TableLength { axis, .. } => {
                format!("pass one {axis} table row per matrix {axis} entry, in matrix order")
            }
            Self::UnsupportedInput { accepted, .. } => {
                format!("{accepted} (see the cytoplex.convert docstring for the inputs it reads)")
            }
            Self::InvalidInput { advice, .. } => {
                format!("{advice}, then convert again")
            }
            Self::CorruptSchema { .. } => {
                String::from("the store breaks docs/format.md section 8; write the store again with cytoplex, or report a bug if cytoplex wrote it")
            }
            Self::OutputExists { .. } => {
                String::from("choose another path, remove the existing one first, or pass overwrite=True to replace an existing file that is not an input (it is replaced only after the new file is complete; a directory is never replaced)")
            }
            Self::UnsupportedExport { advice, .. } => {
                format!("{advice}, then export again")
            }
            Self::InvalidRemoteStore { advice, .. } => {
                format!("{advice}, then open the store again")
            }
            Self::CorruptMember { kind, .. } => {
                format!("the store breaks docs/format.md sections 6 and 7; write the {kind} again with cytoplex, or report a bug if cytoplex wrote it")
            }
            Self::StoreChanged { .. } => {
                String::from("scan it again and rebuild the plan; a plan answers from the data as it was when scanned")
            }
            Self::AggregateGroups { .. } => {
                String::from("change those values before aggregate (with_cells(...) to rename or recode them, filter(...) to drop their cells), or group by another column")
            }
            Self::PseudobulkSamples { fix, .. } => {
                format!("to fit, {fix}")
            }
            Self::AggregateGroupNames { .. } => {
                String::from("the groups become cells, and cell IDs are unique: recode one of the columns before aggregate so no two combinations join to one name (with_cells(...) to replace '_' in its values, for example), or group by fewer columns")
            }
            Self::MultimodalStore { store, modality, folder, .. } => {
                format!("work on one modality, for example cytoplex.scan('{store}').modality('{modality}'); a call that takes the path of a store takes the modality's own, '{folder}'")
            }
            Self::UnknownModality { modalities, .. } => {
                format!("pass one of these names: {}; they are case-sensitive", quoted_list(modalities))
            }
            Self::ModalitiesLeftOut { modality, .. } => {
                format!("write one modality on its own, starting from modality('{modality}'), save them all together with sink_h5mu (a MuData file) or sink_zarr, or take the joint results out: cells.to_polars(), embedding(...).to_numpy()")
            }
            Self::ModalitiesKeepCells { modality, .. } => {
                format!("filter each modality instead, starting from modality('{modality}'), and save them together with cytoplex.sink_modalities; steps that keep the cells, such as neighbors and leiden, can then follow on the new store")
            }
            Self::NoModalities { .. } => {
                String::from("write it with sink_h5ad; to put several atlases in one file, save them as one store with cytoplex.sink_modalities first")
            }
            Self::AbundanceSamples { fix, .. } => {
                format!("to compare them, {fix}")
            }
            Self::TrendCells { fix, .. } => {
                format!("to fit them, {fix}")
            }
            Self::AmbiguousName { candidates, .. } => {
                format!("pass one full name instead, one of {}; where two share a full name, use cell_column(...) or feature_column(...), col(..., layer=...), or cell_embedding(...) or feature_embedding(...)", quoted_list(candidates))
            }
            Self::MixedAxes { .. } => {
                String::from("combine expressions of one axis only: cell_column(...) with cell_column(...), feature_column(...) with feature_column(...)")
            }
            Self::RemovedFeature { feature, removed_by } => {
                format!("read '{feature}' before '{removed_by}', or change the filter to keep it")
            }
            Self::AmbiguousSymbol { feature_ids, .. } => {
                format!("name the feature by its ID, one of {}", quoted_list(feature_ids))
            }
            Self::ExpressionOperand { operation, accepted, got, .. } => {
                format!("pass {accepted} to '{operation}', or use an operation that accepts {got}")
            }
            Self::ExpressionTruthValue { .. } => {
                String::from("combine conditions with &, | and ~ instead of and, or and not, and write a < b < c as (a < b) & (b < c); an expression is evaluated only when the plan runs")
            }
            Self::ExpressionDepth { .. } => {
                String::from("build long chains as a balanced tree, combining pairs and then pairs of pairs, instead of adding one term at a time")
            }
            Self::ColNameSyntax { .. } => {
                String::from("write a short name such as 'CD3E' or 'cluster', or a full name '<prefix>:<name>' such as 'log1p:CD3E' or 'meta:cluster'")
            }
            Self::EmbeddingComponent { constructor, name, .. } => {
                format!("pass the component as an int from 0, such as {constructor}('{name}', 0) for the first one")
            }
            Self::UnknownName { name, .. } => {
                format!("names are matched exactly, case included; check '{name}' against the store's schema, and name a feature by its symbol alone with col(symbol, by='symbol')")
            }
            Self::NoDefaultLayer { layers, .. } => {
                format!("set one with .with_default_layer(...) before resolving, or name the layer; the store has {}", quoted_list(layers))
            }
            Self::NullComparison { suggestion, .. } => {
                format!("write {suggestion} instead; missing values are null (R9)")
            }
            Self::RecomputeOperand { example, .. } => {
                format!("call .recompute() on the column read itself, then build on the result: write {example} first")
            }
            Self::InvalidChoice { parameter, accepted, .. } => {
                format!("{parameter} takes one of {}", quoted_list(accepted))
            }
            Self::InvalidArgument { parameter, accepted, .. } => {
                format!("pass {accepted} as {parameter}")
            }
            Self::PlanEnded { method, sink } => {
                format!("add '{method}' before '{sink}', or build a new plan from the store that '{sink}' writes")
            }
            Self::InvalidPlanJson { .. } => {
                String::from("pass the text Atlas.to_json() wrote, unchanged; to change a plan, build it with plan methods and write it again")
            }
            Self::PlanJsonVersion { .. } => {
                String::from("load it with the cytoplex version that wrote it, or build the plan again with this one and write it with Atlas.to_json()")
            }
            Self::PeekNeedsData { step, .. } => {
                format!("run the plan for its cell table with cells.to_polars() or select(...), or call peek() on the plan before '{step}'")
            }
            Self::DefaultNameTaken { name, existing, .. } => {
                format!("pass into= with a new name (such as into='{name}_2'), or into='{existing}' to replace it")
            }
            Self::SizeNeedsRun { counter, .. } => {
                format!("count them with {counter}(), which runs the plan, or read shape before the filter")
            }
            Self::NameOnBothAxes { cell_match, feature_match, .. } => {
                format!("say which with axis='cells' or axis='features', or write the one you mean, such as {cell_match} or {feature_match}")
            }
            Self::AxisMismatch { axis, expected, .. } => {
                format!("leave axis out, or pass axis='{expected}'; to work on the {axis}, write an expression of the {axis}")
            }
            Self::ReferenceOverlap { .. } => {
                String::from("check that both have the same feature IDs (Ensembl IDs or symbols) and genome, and that no earlier step dropped the reference's features; a lower min_overlap accepts it, and each missing feature then counts as its mean in the reference")
            }
            Self::ReferenceUnusable { fix, .. } => {
                format!("to use it, {fix}")
            }
            Self::StaleColumn { column, changed_by } => {
                format!("call .recompute() on '{column}' after '{changed_by}', or read it before that step")
            }
            Self::NoLineage { column, .. } => {
                format!("only derived columns written by cytoplex record their lineage (schema.json); read '{column}' as stored, or compute it again from the matrix")
            }
            Self::NoRecipe { column, .. } => {
                format!("only stores written by a cytoplex sink hold the plan that computed a column (provenance.json); read '{column}' as stored, or compute it again from the matrix")
            }
            Self::NoProvenancePlan { .. } => {
                String::from("only stores written by sink_zarr hold the plan that made them; a store from convert records its input file instead (metadata()['source']), and in one from sink_modalities each modality holds its own plan")
            }
            Self::MemoryLimit { required_bytes, .. } => {
                format!("raise memory_limit to at least {required_bytes} bytes, or select fewer cells or features before this step")
            }
            Self::DenseTooLarge { .. } => {
                String::from("select fewer cells or features first, take a sparse copy with to_scipy(), or raise max_bytes if the memory is there")
            }
            Self::MissingKernel { .. } => {
                String::from("pass device='auto' to fall back to the CPU for this step, or device='cpu'")
            }
            Self::ThreadStart { .. } => {
                String::from("pass fewer threads, or raise the process's limit on threads")
            }
            Self::Cancelled { .. } => {
                String::from("run the plan again to compute it; a cancelled run returns and writes nothing")
            }
            Self::DeviceNotFound { .. } => {
                String::from("pass on(device='auto') to use the GPU found, if any, and the CPU for the rest, or on(device='cpu'); explain() shows each step's device")
            }
            Self::DeviceFailure { .. } => {
                String::from("run the plan with on(device='cpu'); if the GPU ran out of memory, pass a smaller memory_limit so blocks are smaller")
            }
            Self::NotImplementedYet { .. } => {
                String::from("inspect the data without reading it through names(), schema() and estimate() until then")
            }
            Self::PlotNotFound { solution, .. } => {
                format!("{solution}; dir(atlas.pl) lists the plots")
            }
            Self::PackageVersion { .. } => {
                String::from("upgrade it: pip install --upgrade 'cytoplex[plot]'")
            }
        }
    }

    /// The structured fields as `(name, value)` pairs, in `errors.toml` order.
    pub fn fields(&self) -> Vec<(&'static str, FieldValue)> {
        match self {
            Self::DuplicateIds { axis, n_duplicated, ids } => vec![
                ("axis", FieldValue::Str(axis.clone())),
                ("n_duplicated", FieldValue::Int(*n_duplicated)),
                ("ids", FieldValue::StrList(ids.clone())),
            ],
            Self::InvalidMemberName { kind, name, rule } => vec![
                ("kind", FieldValue::Str(kind.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("rule", FieldValue::Str(rule.clone())),
            ],
            Self::MemberExists { kind, name, existing } => vec![
                ("kind", FieldValue::Str(kind.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("existing", FieldValue::Str(existing.clone())),
            ],
            Self::InvalidParameter { parameter, value, accepted } => vec![
                ("parameter", FieldValue::Str(parameter.clone())),
                ("value", FieldValue::Str(value.clone())),
                ("accepted", FieldValue::Str(accepted.clone())),
            ],
            Self::LimitExceeded { quantity, value, limit, advice } => vec![
                ("quantity", FieldValue::Str(quantity.clone())),
                ("value", FieldValue::Int(*value)),
                ("limit", FieldValue::Int(*limit)),
                ("advice", FieldValue::Str(advice.clone())),
            ],
            Self::InvalidSparseMatrix { layer, problem } => vec![
                ("layer", FieldValue::Str(layer.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::CorruptLayer { layer, problem } => vec![
                ("layer", FieldValue::Str(layer.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::LayerDtype { layer, stored, requested } => vec![
                ("layer", FieldValue::Str(layer.clone())),
                ("stored", FieldValue::Str(stored.clone())),
                ("requested", FieldValue::Str(requested.clone())),
            ],
            Self::MissingMember { kind, name, store, suggestions } => vec![
                ("kind", FieldValue::Str(kind.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("store", FieldValue::Str(store.clone())),
                ("suggestions", FieldValue::StrList(suggestions.to_vec())),
            ],
            Self::StoreIo { operation, path, detail } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("path", FieldValue::Str(path.clone())),
                ("detail", FieldValue::Str(detail.clone())),
            ],
            Self::InvalidIds { axis, n_invalid, problem, rows } => vec![
                ("axis", FieldValue::Str(axis.clone())),
                ("n_invalid", FieldValue::Int(*n_invalid)),
                ("problem", FieldValue::Str(problem.clone())),
                ("rows", FieldValue::StrList(rows.clone())),
            ],
            Self::InvalidTableColumn { axis, column, problem, accepted } => vec![
                ("axis", FieldValue::Str(axis.clone())),
                ("column", FieldValue::Str(column.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("accepted", FieldValue::Str(accepted.clone())),
            ],
            Self::CorruptTable { path, problem } => vec![
                ("path", FieldValue::Str(path.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::InvalidSelection { axis, problem, n_axis } => vec![
                ("axis", FieldValue::Str(axis.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("n_axis", FieldValue::Int(*n_axis)),
            ],
            Self::UnsupportedFormatVersion { store, found, supported } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("found", FieldValue::Str(found.clone())),
                ("supported", FieldValue::StrList(supported.clone())),
            ],
            Self::NotAStore { store, problem } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::InvalidCellBlock { context, problem } => vec![
                ("context", FieldValue::Str(context.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::StoreExists { path, problem } => vec![
                ("path", FieldValue::Str(path.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::TableLength { axis, n_rows, n_axis } => vec![
                ("axis", FieldValue::Str(axis.clone())),
                ("n_rows", FieldValue::Int(*n_rows)),
                ("n_axis", FieldValue::Int(*n_axis)),
            ],
            Self::UnsupportedInput { path, problem, accepted } => vec![
                ("path", FieldValue::Str(path.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("accepted", FieldValue::Str(accepted.clone())),
            ],
            Self::InvalidInput { path, location, problem, advice } => vec![
                ("path", FieldValue::Str(path.clone())),
                ("location", FieldValue::Str(location.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("advice", FieldValue::Str(advice.clone())),
            ],
            Self::CorruptSchema { store, problem } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::OutputExists { path, problem } => vec![
                ("path", FieldValue::Str(path.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::UnsupportedExport { location, path, problem, advice } => vec![
                ("location", FieldValue::Str(location.clone())),
                ("path", FieldValue::Str(path.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("advice", FieldValue::Str(advice.clone())),
            ],
            Self::InvalidRemoteStore { url, problem, advice } => vec![
                ("url", FieldValue::Str(url.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("advice", FieldValue::Str(advice.clone())),
            ],
            Self::CorruptMember { kind, name, problem } => vec![
                ("kind", FieldValue::Str(kind.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::StoreChanged { store, problem } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::AggregateGroups { by, problem } => vec![
                ("by", FieldValue::Str(by.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::PseudobulkSamples { condition, problem, fix } => vec![
                ("condition", FieldValue::Str(condition.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("fix", FieldValue::Str(fix.clone())),
            ],
            Self::AggregateGroupNames { by, name, first, second } => vec![
                ("by", FieldValue::Str(by.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("first", FieldValue::Str(first.clone())),
                ("second", FieldValue::Str(second.clone())),
            ],
            Self::MultimodalStore { store, modalities, modality, folder } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("modalities", FieldValue::StrList(modalities.clone())),
                ("modality", FieldValue::Str(modality.clone())),
                ("folder", FieldValue::Str(folder.clone())),
            ],
            Self::UnknownModality { name, store, modalities } => vec![
                ("name", FieldValue::Str(name.clone())),
                ("store", FieldValue::Str(store.clone())),
                ("modalities", FieldValue::StrList(modalities.clone())),
            ],
            Self::ModalitiesLeftOut { method, store, modalities, modality } => vec![
                ("method", FieldValue::Str(method.clone())),
                ("store", FieldValue::Str(store.clone())),
                ("modalities", FieldValue::StrList(modalities.clone())),
                ("modality", FieldValue::Str(modality.clone())),
            ],
            Self::ModalitiesKeepCells { store, step, modalities, modality } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("step", FieldValue::Str(step.clone())),
                ("modalities", FieldValue::StrList(modalities.clone())),
                ("modality", FieldValue::Str(modality.clone())),
            ],
            Self::NoModalities { method, store } => vec![
                ("method", FieldValue::Str(method.clone())),
                ("store", FieldValue::Str(store.clone())),
            ],
            Self::AbundanceSamples { condition, problem, fix } => vec![
                ("condition", FieldValue::Str(condition.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("fix", FieldValue::Str(fix.clone())),
            ],
            Self::TrendCells { column, problem, fix } => vec![
                ("column", FieldValue::Str(column.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("fix", FieldValue::Str(fix.clone())),
            ],
            Self::AmbiguousName { name, candidates } => vec![
                ("name", FieldValue::Str(name.clone())),
                ("candidates", FieldValue::StrList(candidates.clone())),
            ],
            Self::MixedAxes { operation, cell_expression, feature_expression } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("cell_expression", FieldValue::Str(cell_expression.clone())),
                ("feature_expression", FieldValue::Str(feature_expression.clone())),
            ],
            Self::RemovedFeature { feature, removed_by } => vec![
                ("feature", FieldValue::Str(feature.clone())),
                ("removed_by", FieldValue::Str(removed_by.clone())),
            ],
            Self::AmbiguousSymbol { symbol, feature_ids } => vec![
                ("symbol", FieldValue::Str(symbol.clone())),
                ("feature_ids", FieldValue::StrList(feature_ids.clone())),
            ],
            Self::ExpressionOperand { operation, accepted, got, operand } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("accepted", FieldValue::Str(accepted.clone())),
                ("got", FieldValue::Str(got.clone())),
                ("operand", FieldValue::Str(operand.clone())),
            ],
            Self::ExpressionTruthValue { expression } => vec![
                ("expression", FieldValue::Str(expression.clone())),
            ],
            Self::ExpressionDepth { operation, depth, limit } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("depth", FieldValue::Int(*depth)),
                ("limit", FieldValue::Int(*limit)),
            ],
            Self::ColNameSyntax { name, problem } => vec![
                ("name", FieldValue::Str(name.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::EmbeddingComponent { constructor, name, got, component } => vec![
                ("constructor", FieldValue::Str(constructor.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("got", FieldValue::Str(got.clone())),
                ("component", FieldValue::Str(component.clone())),
            ],
            Self::UnknownName { kind, name, expression, problem, suggestions } => vec![
                ("kind", FieldValue::Str(kind.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("expression", FieldValue::Str(expression.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("suggestions", FieldValue::StrList(suggestions.to_vec())),
            ],
            Self::NoDefaultLayer { expression, layers } => vec![
                ("expression", FieldValue::Str(expression.clone())),
                ("layers", FieldValue::StrList(layers.clone())),
            ],
            Self::NullComparison { operation, expression, suggestion } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("expression", FieldValue::Str(expression.clone())),
                ("suggestion", FieldValue::Str(suggestion.clone())),
            ],
            Self::RecomputeOperand { expression, example } => vec![
                ("expression", FieldValue::Str(expression.clone())),
                ("example", FieldValue::Str(example.clone())),
            ],
            Self::InvalidChoice { function, parameter, value, accepted } => vec![
                ("function", FieldValue::Str(function.clone())),
                ("parameter", FieldValue::Str(parameter.clone())),
                ("value", FieldValue::Str(value.clone())),
                ("accepted", FieldValue::StrList(accepted.clone())),
            ],
            Self::InvalidArgument { function, parameter, value, problem, accepted } => vec![
                ("function", FieldValue::Str(function.clone())),
                ("parameter", FieldValue::Str(parameter.clone())),
                ("value", FieldValue::Str(value.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("accepted", FieldValue::Str(accepted.clone())),
            ],
            Self::PlanEnded { method, sink } => vec![
                ("method", FieldValue::Str(method.clone())),
                ("sink", FieldValue::Str(sink.clone())),
            ],
            Self::InvalidPlanJson { location, problem } => vec![
                ("location", FieldValue::Str(location.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::PlanJsonVersion { found, supported } => vec![
                ("found", FieldValue::Int(*found)),
                ("supported", FieldValue::Int(*supported)),
            ],
            Self::PeekNeedsData { step, member } => vec![
                ("step", FieldValue::Str(step.clone())),
                ("member", FieldValue::Str(member.clone())),
            ],
            Self::DefaultNameTaken { method, kind, name, existing } => vec![
                ("method", FieldValue::Str(method.clone())),
                ("kind", FieldValue::Str(kind.clone())),
                ("name", FieldValue::Str(name.clone())),
                ("existing", FieldValue::Str(existing.clone())),
            ],
            Self::SizeNeedsRun { axis, bound, counter } => vec![
                ("axis", FieldValue::Str(axis.clone())),
                ("bound", FieldValue::Int(*bound)),
                ("counter", FieldValue::Str(counter.clone())),
            ],
            Self::NameOnBothAxes { name, operation, cell_match, feature_match } => vec![
                ("name", FieldValue::Str(name.clone())),
                ("operation", FieldValue::Str(operation.clone())),
                ("cell_match", FieldValue::Str(cell_match.clone())),
                ("feature_match", FieldValue::Str(feature_match.clone())),
            ],
            Self::AxisMismatch { operation, axis, expression, expected } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("axis", FieldValue::Str(axis.clone())),
                ("expression", FieldValue::Str(expression.clone())),
                ("expected", FieldValue::Str(expected.clone())),
            ],
            Self::ReferenceOverlap { reference, found, features, min_overlap, missing } => vec![
                ("reference", FieldValue::Str(reference.clone())),
                ("found", FieldValue::Int(*found)),
                ("features", FieldValue::Int(*features)),
                ("min_overlap", FieldValue::Str(min_overlap.clone())),
                ("missing", FieldValue::Str(missing.clone())),
            ],
            Self::ReferenceUnusable { reference, problem, fix } => vec![
                ("reference", FieldValue::Str(reference.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("fix", FieldValue::Str(fix.clone())),
            ],
            Self::StaleColumn { column, changed_by } => vec![
                ("column", FieldValue::Str(column.clone())),
                ("changed_by", FieldValue::Str(changed_by.clone())),
            ],
            Self::NoLineage { expression, kind, column } => vec![
                ("expression", FieldValue::Str(expression.clone())),
                ("kind", FieldValue::Str(kind.clone())),
                ("column", FieldValue::Str(column.clone())),
            ],
            Self::NoRecipe { expression, kind, column, problem } => vec![
                ("expression", FieldValue::Str(expression.clone())),
                ("kind", FieldValue::Str(kind.clone())),
                ("column", FieldValue::Str(column.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::NoProvenancePlan { store, problem } => vec![
                ("store", FieldValue::Str(store.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::MemoryLimit { required_bytes, limit_bytes } => vec![
                ("required_bytes", FieldValue::Int(*required_bytes)),
                ("limit_bytes", FieldValue::Int(*limit_bytes)),
            ],
            Self::DenseTooLarge { method, n_rows, n_columns, required_bytes, problem } => vec![
                ("method", FieldValue::Str(method.clone())),
                ("n_rows", FieldValue::Int(*n_rows)),
                ("n_columns", FieldValue::Int(*n_columns)),
                ("required_bytes", FieldValue::Int(*required_bytes)),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::MissingKernel { operation, device } => vec![
                ("operation", FieldValue::Str(operation.clone())),
                ("device", FieldValue::Str(device.clone())),
            ],
            Self::ThreadStart { threads, problem } => vec![
                ("threads", FieldValue::Int(*threads)),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::Cancelled { done, total } => vec![
                ("done", FieldValue::Int(*done)),
                ("total", FieldValue::Int(*total)),
            ],
            Self::DeviceNotFound { device, problem, found } => vec![
                ("device", FieldValue::Str(device.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("found", FieldValue::Str(found.clone())),
            ],
            Self::DeviceFailure { device, operation, problem } => vec![
                ("device", FieldValue::Str(device.clone())),
                ("operation", FieldValue::Str(operation.clone())),
                ("problem", FieldValue::Str(problem.clone())),
            ],
            Self::NotImplementedYet { method, task } => vec![
                ("method", FieldValue::Str(method.clone())),
                ("task", FieldValue::Str(task.clone())),
            ],
            Self::PlotNotFound { name, problem, suggestions, solution } => vec![
                ("name", FieldValue::Str(name.clone())),
                ("problem", FieldValue::Str(problem.clone())),
                ("suggestions", FieldValue::StrList(suggestions.to_vec())),
                ("solution", FieldValue::Str(solution.clone())),
            ],
            Self::PackageVersion { feature, package, least, version } => vec![
                ("feature", FieldValue::Str(feature.clone())),
                ("package", FieldValue::Str(package.clone())),
                ("least", FieldValue::Str(least.clone())),
                ("version", FieldValue::Str(version.clone())),
            ],
        }
    }

    /// One error per registered code, built from the `example` values in
    /// `errors.toml` (for tests and docs).
    pub fn examples() -> Vec<Self> {
        vec![
            Self::DuplicateIds {
                axis: "features".to_owned(),
                n_duplicated: 12,
                ids: vec!["ENSG01".to_owned(), "ENSG02".to_owned()],
            },
            Self::InvalidMemberName {
                kind: "layer".to_owned(),
                name: "log1p/counts".to_owned(),
                rule: "character '/' is not allowed".to_owned(),
            },
            Self::MemberExists {
                kind: "layer".to_owned(),
                name: "Counts".to_owned(),
                existing: "counts".to_owned(),
            },
            Self::InvalidParameter {
                parameter: "nnz_shard_size".to_owned(),
                value: "1000".to_owned(),
                accepted: "a positive multiple of nnz_chunk_size (256)".to_owned(),
            },
            Self::LimitExceeded {
                quantity: "cell_block_size * feature_block_size".to_owned(),
                value: 8589934592,
                limit: 4294967295,
                advice: "use smaller cell_block_size or feature_block_size".to_owned(),
            },
            Self::InvalidSparseMatrix {
                layer: "counts".to_owned(),
                problem: "row 4: feature index 7 follows 9; indices must be strictly increasing".to_owned(),
            },
            Self::CorruptLayer {
                layer: "counts".to_owned(),
                problem: "tile (0, 2): indptr ends at 5 but tile_offsets gives 7 entries".to_owned(),
            },
            Self::LayerDtype {
                layer: "counts".to_owned(),
                stored: "uint32".to_owned(),
                requested: "float32".to_owned(),
            },
            Self::MissingMember {
                kind: "layer".to_owned(),
                name: "count".to_owned(),
                store: "pbmc.cpx".to_owned(),
                suggestions: vec!["counts".to_owned()].into_boxed_slice(),
            },
            Self::StoreIo {
                operation: "write array".to_owned(),
                path: "pbmc.cpx/layers/counts/data".to_owned(),
                detail: "No space left on device (os error 28)".to_owned(),
            },
            Self::InvalidIds {
                axis: "cells".to_owned(),
                n_invalid: 2,
                problem: "null".to_owned(),
                rows: vec!["3".to_owned(), "17".to_owned()],
            },
            Self::InvalidTableColumn {
                axis: "cells".to_owned(),
                column: "sample".to_owned(),
                problem: "has dtype Categorical, which v0 stores do not allow".to_owned(),
                accepted: "cast it to String or to an Enum with fixed categories".to_owned(),
            },
            Self::CorruptTable {
                path: "pbmc.cpx/cells.parquet".to_owned(),
                problem: "the first column is 'barcode', not 'cell_id'".to_owned(),
            },
            Self::InvalidSelection {
                axis: "features".to_owned(),
                problem: "position 2 is feature 7, which does not follow feature 9".to_owned(),
                n_axis: 2000,
            },
            Self::UnsupportedFormatVersion {
                store: "pbmc.cpx".to_owned(),
                found: "0.5".to_owned(),
                supported: vec!["0.1".to_owned(), "0.2".to_owned(), "0.3".to_owned(), "0.4".to_owned()],
            },
            Self::NotAStore {
                store: "pbmc.cpx".to_owned(),
                problem: "no root zarr.json".to_owned(),
            },
            Self::InvalidCellBlock {
                context: "StoreWriter.push, layer 'counts'".to_owned(),
                problem: "the block has 2000 features but the store has 32738".to_owned(),
            },
            Self::StoreExists {
                path: "pbmc.cpx".to_owned(),
                problem: "a cytoplex store already exists there".to_owned(),
            },
            Self::TableLength {
                axis: "cells".to_owned(),
                n_rows: 2699,
                n_axis: 2700,
            },
            Self::UnsupportedInput {
                path: "pbmc.h5ad:/X".to_owned(),
                problem: "encoding-type 'awkward-array' is not supported".to_owned(),
                accepted: "store X as an array, csr_matrix or csc_matrix (anndata >= 0.8 writes these)".to_owned(),
            },
            Self::InvalidInput {
                path: "pbmc.h5ad:/X".to_owned(),
                location: "cell 4, feature 17".to_owned(),
                problem: "integer value -3 is negative".to_owned(),
                advice: "integer matrices become uint32 layers; cast X to float32 in anndata before converting to keep negative values".to_owned(),
            },
            Self::CorruptSchema {
                store: "pbmc.cpx".to_owned(),
                problem: "it does not match the format (unknown variant `int64`, expected `float32` or `uint32` at line 7 column 40)".to_owned(),
            },
            Self::OutputExists {
                path: "pbmc.h5ad".to_owned(),
                problem: "a file already exists there".to_owned(),
            },
            Self::UnsupportedExport {
                location: "cells column 'a/b'".to_owned(),
                path: "pbmc.h5ad".to_owned(),
                problem: "h5ad names cannot contain '/'".to_owned(),
                advice: "rename the column without '/'".to_owned(),
            },
            Self::InvalidRemoteStore {
                url: "s3://bucket/pbmc.cpx".to_owned(),
                problem: "unknown storage option 'aws_acess_key_id'".to_owned(),
                advice: "use an option key object_store accepts for s3, such as aws_access_key_id, aws_secret_access_key, aws_region, aws_endpoint or allow_http".to_owned(),
            },
            Self::CorruptMember {
                kind: "graph".to_owned(),
                name: "connectivities".to_owned(),
                problem: "row 4: index 7 follows 9; indices must be strictly increasing".to_owned(),
            },
            Self::StoreChanged {
                store: "pbmc.cpx".to_owned(),
                problem: "the file was written to or replaced (its modification time is another)".to_owned(),
            },
            Self::AggregateGroups {
                by: "metacells".to_owned(),
                problem: "a group is named '' and a cell ID is never empty (format.md section 5.2)".to_owned(),
            },
            Self::PseudobulkSamples {
                condition: "condition".to_owned(),
                problem: "2 samples for 2 coefficients leave no replicate to estimate a dispersion".to_owned(),
                fix: "aggregate more samples per condition, or drop a covariate".to_owned(),
            },
            Self::AggregateGroupNames {
                by: "'sample', 'cell_type'".to_owned(),
                name: "s_1_T".to_owned(),
                first: "'s_1', 'T'".to_owned(),
                second: "'s', '1_T'".to_owned(),
            },
            Self::MultimodalStore {
                store: "cite.cpx".to_owned(),
                modalities: vec!["rna".to_owned(), "protein".to_owned()],
                modality: "rna".to_owned(),
                folder: "cite.cpx/modalities/rna".to_owned(),
            },
            Self::UnknownModality {
                name: "adt".to_owned(),
                store: "cite.cpx".to_owned(),
                modalities: vec!["rna".to_owned(), "protein".to_owned()],
            },
            Self::ModalitiesLeftOut {
                method: "sink_h5ad".to_owned(),
                store: "cite.cpx".to_owned(),
                modalities: vec!["rna".to_owned(), "protein".to_owned()],
                modality: "rna".to_owned(),
            },
            Self::ModalitiesKeepCells {
                store: "cite.cpx".to_owned(),
                step: "filter".to_owned(),
                modalities: vec!["rna".to_owned(), "protein".to_owned()],
                modality: "rna".to_owned(),
            },
            Self::NoModalities {
                method: "sink_h5mu".to_owned(),
                store: "pbmc.cpx".to_owned(),
            },
            Self::AbundanceSamples {
                condition: "condition".to_owned(),
                problem: "condition 'stim' has a single sample, which does not show how much samples of one condition differ".to_owned(),
                fix: "add a sample of that condition, or drop the condition with a filter".to_owned(),
            },
            Self::TrendCells {
                column: "dpt_pseudotime".to_owned(),
                problem: "every cell has the same value, 0".to_owned(),
                fix: "pass a column that varies over the cells".to_owned(),
            },
            Self::AmbiguousName {
                name: "CD3E".to_owned(),
                candidates: vec!["meta:CD3E".to_owned(), "log1p:CD3E".to_owned()],
            },
            Self::MixedAxes {
                operation: "&".to_owned(),
                cell_expression: "cell_column('n_features') > 200".to_owned(),
                feature_expression: "feature_column('highly_variable')".to_owned(),
            },
            Self::RemovedFeature {
                feature: "MALAT1".to_owned(),
                removed_by: "filter_features".to_owned(),
            },
            Self::AmbiguousSymbol {
                symbol: "TBCE".to_owned(),
                feature_ids: vec!["ENSG00000284770".to_owned(), "ENSG00000285053".to_owned()],
            },
            Self::ExpressionOperand {
                operation: "str.starts_with".to_owned(),
                accepted: "a string expression".to_owned(),
                got: "a numeric expression".to_owned(),
                operand: "cell_column('n_features') + 1".to_owned(),
            },
            Self::ExpressionTruthValue {
                expression: "cell_column('n_features') > 200".to_owned(),
            },
            Self::ExpressionDepth {
                operation: "+".to_owned(),
                depth: 1001,
                limit: 1000,
            },
            Self::ColNameSyntax {
                name: "log1p:".to_owned(),
                problem: "nothing follows 'log1p:'".to_owned(),
            },
            Self::EmbeddingComponent {
                constructor: "cell_embedding".to_owned(),
                name: "pca".to_owned(),
                got: "a negative int".to_owned(),
                component: "-1".to_owned(),
            },
            Self::UnknownName {
                kind: "name".to_owned(),
                name: "CD3".to_owned(),
                expression: "col('CD3')".to_owned(),
                problem: "it is not a column of the cell table, a feature ID or a gene symbol".to_owned(),
                suggestions: vec!["CD3E (gene symbol)".to_owned(), "CD3D (gene symbol)".to_owned(), "CD3G (gene symbol)".to_owned()].into_boxed_slice(),
            },
            Self::NoDefaultLayer {
                expression: "col('CD3E')".to_owned(),
                layers: vec!["counts".to_owned(), "log1p".to_owned()],
            },
            Self::NullComparison {
                operation: "==".to_owned(),
                expression: "cell_column('cell_type') == None".to_owned(),
                suggestion: "cell_column('cell_type').is_null()".to_owned(),
            },
            Self::RecomputeOperand {
                expression: "cell_column('n_features') + 1".to_owned(),
                example: "cell_column('n_features').recompute()".to_owned(),
            },
            Self::InvalidChoice {
                function: "col".to_owned(),
                parameter: "by".to_owned(),
                value: "'name'".to_owned(),
                accepted: vec!["id".to_owned(), "symbol".to_owned()],
            },
            Self::InvalidArgument {
                function: "pca".to_owned(),
                parameter: "n_components".to_owned(),
                value: "0".to_owned(),
                problem: "a PCA needs at least one component".to_owned(),
                accepted: "an int from 1 to 2000".to_owned(),
            },
            Self::PlanEnded {
                method: "log1p".to_owned(),
                sink: "sink_zarr".to_owned(),
            },
            Self::InvalidPlanJson {
                location: "node 2 (filter_cells), predicate entry 3".to_owned(),
                problem: "entry 3 reads entry 5, which is not written before it".to_owned(),
            },
            Self::PlanJsonVersion {
                found: 1,
                supported: 2,
            },
            Self::PeekNeedsData {
                step: "with_cells".to_owned(),
                member: "layer:counts".to_owned(),
            },
            Self::DefaultNameTaken {
                method: "log1p".to_owned(),
                kind: "layer".to_owned(),
                name: "log1p".to_owned(),
                existing: "log1p".to_owned(),
            },
            Self::SizeNeedsRun {
                axis: "cells".to_owned(),
                bound: 2700,
                counter: "count_cells".to_owned(),
            },
            Self::NameOnBothAxes {
                name: "label".to_owned(),
                operation: "filter".to_owned(),
                cell_match: "cell_column('label')".to_owned(),
                feature_match: "feature_column('label')".to_owned(),
            },
            Self::AxisMismatch {
                operation: "filter".to_owned(),
                axis: "features".to_owned(),
                expression: "cell_column('n_features') > 200".to_owned(),
                expected: "cells".to_owned(),
            },
            Self::ReferenceOverlap {
                reference: "reference.cpx".to_owned(),
                found: 312,
                features: 2000,
                min_overlap: "0.8".to_owned(),
                missing: "'ENSG00000187634', 'ENSG00000188976', ...".to_owned(),
            },
            Self::ReferenceUnusable {
                reference: "reference.cpx".to_owned(),
                problem: "it has no layer 'log1p', which its pca read".to_owned(),
                fix: "write the reference with that layer in it".to_owned(),
            },
            Self::StaleColumn {
                column: "n_features".to_owned(),
                changed_by: "filter_features".to_owned(),
            },
            Self::NoLineage {
                expression: "cell_column('n_features').recompute()".to_owned(),
                kind: "cell column".to_owned(),
                column: "n_features".to_owned(),
            },
            Self::NoRecipe {
                expression: "cell_column('n_features').recompute()".to_owned(),
                kind: "cell column".to_owned(),
                column: "n_features".to_owned(),
                problem: "provenance.json records no plan (lineage names node 3)".to_owned(),
            },
            Self::NoProvenancePlan {
                store: "pbmc.cpx".to_owned(),
                problem: "provenance.json records no plan (it was not written by one plan)".to_owned(),
            },
            Self::MemoryLimit {
                required_bytes: 6000000000,
                limit_bytes: 4000000000,
            },
            Self::DenseTooLarge {
                method: "Matrix.to_dense".to_owned(),
                n_rows: 2700,
                n_columns: 32738,
                required_bytes: 353570400,
                problem: "max_bytes is 1000000".to_owned(),
            },
            Self::MissingKernel {
                operation: "leiden".to_owned(),
                device: "cuda".to_owned(),
            },
            Self::ThreadStart {
                threads: 64,
                problem: "Resource temporarily unavailable (os error 35)".to_owned(),
            },
            Self::Cancelled {
                done: 4096,
                total: 16384,
            },
            Self::DeviceNotFound {
                device: "cuda".to_owned(),
                problem: "this cytoplex was built without the 'cuda' feature".to_owned(),
                found: "cpu, metal".to_owned(),
            },
            Self::DeviceFailure {
                device: "metal".to_owned(),
                operation: "log1p".to_owned(),
                problem: "out of memory".to_owned(),
            },
            Self::NotImplementedYet {
                method: "Matrix.to_scipy".to_owned(),
                task: "7.5".to_owned(),
            },
            Self::PlotNotFound {
                name: "umpa".to_owned(),
                problem: "cellestial has no such plot of an atlas".to_owned(),
                suggestions: vec!["umap".to_owned()].into_boxed_slice(),
                solution: "check the spelling".to_owned(),
            },
            Self::PackageVersion {
                feature: "atlas.pl".to_owned(),
                package: "cellestial".to_owned(),
                least: "1.1.1".to_owned(),
                version: "1.1.0".to_owned(),
            },
        ]
    }
}
