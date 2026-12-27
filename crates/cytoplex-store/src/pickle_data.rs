//! A reader of Python pickle files that cannot run code (issue #38, plan 6.27).
//!
//! A pickle is a program for a small stack machine. Python's `pickle.load` imports and
//! calls whatever the file names, so opening one from a stranger can do anything. This
//! reader is another machine for the same files, without the means to do that: it builds
//! inert [`Item`]s and has no Python, no imports and no calls.
//!
//! Does: read the opcodes that build numbers, text, bytes, lists, tuples and dicts; keep a
//! class or function the file names only if it is one of [`Name`]'s (numpy's arrays,
//! scikit-learn's two linear classifiers and its scaler), as a word; and note "this name,
//! these arguments, this state" where Python would call it. Decode numpy arrays of floats
//! and of text from such notes, checking every length. Anything else in the file ends the
//! reading: another name, another opcode, a missing item, a length beyond the file.
//! Does not: know what the data mean (see `celltypist.rs`), or read protocols 0 and 1 or
//! the byte strings of protocol 2, which nobody distributes models in.
//!
//! Safe on any input: `#![forbid(unsafe_code)]` holds for the crate; items refer to each
//! other by number, so a file that repeats or nests an item cannot make the reader copy it
//! or recurse; and each opcode makes at most one item, so memory follows the file's size.

use std::collections::{HashMap, HashSet};

/// Why a file is refused: the sentence `CellTypistModel::read` shows in its `CP-E215`.
#[derive(Debug)]
pub(crate) struct Refusal(pub(crate) String);

impl<T: Into<String>> From<T> for Refusal {
    fn from(problem: T) -> Self {
        Self(problem.into())
    }
}

pub(crate) fn refuse<T>(problem: impl Into<Refusal>) -> Result<T, Refusal> {
    Err(problem.into())
}

/// The number of an item.
pub(crate) type ItemId = usize;

/// The classes and functions a file may name. They are never looked up or called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Name {
    LinearClassifier,
    StandardScaler,
    /// What a trained `SGDClassifier` keeps of its loss function: not used.
    Loss,
    /// numpy's function that makes an empty array to be filled by a state.
    Reconstruct,
    /// numpy's function that makes an array of bytes (pickle protocol 5).
    FromBuffer,
    /// numpy's function that makes one number.
    Scalar,
    Array,
    Dtype,
    /// `str`, which pandas puts into a dtype's metadata.
    Text,
}

impl Name {
    /// The name `module.name`, if a file may have it.
    fn allowed(module: &str, name: &str) -> Option<Self> {
        Some(match (module, name) {
            (
                "sklearn.linear_model._logistic" | "sklearn.linear_model.logistic",
                "LogisticRegression",
            )
            | (
                "sklearn.linear_model._stochastic_gradient"
                | "sklearn.linear_model.stochastic_gradient",
                "SGDClassifier",
            ) => Self::LinearClassifier,
            ("sklearn.preprocessing._data" | "sklearn.preprocessing.data", "StandardScaler") => {
                Self::StandardScaler
            }
            ("sklearn._loss._loss", "CyHalfBinomialLoss")
            | ("sklearn.linear_model._sgd_fast" | "sklearn.linear_model.sgd_fast", "Log") => {
                Self::Loss
            }
            ("numpy.core.multiarray" | "numpy._core.multiarray", "_reconstruct") => {
                Self::Reconstruct
            }
            ("numpy.core.numeric" | "numpy._core.numeric", "_frombuffer") => Self::FromBuffer,
            ("numpy.core.multiarray" | "numpy._core.multiarray", "scalar") => Self::Scalar,
            ("numpy", "ndarray") => Self::Array,
            ("numpy", "dtype") => Self::Dtype,
            ("builtins", "str") => Self::Text,
            _ => return None,
        })
    }

    /// Whether Python would call it with arguments (`REDUCE`).
    fn is_function(self) -> bool {
        matches!(
            self,
            Self::Loss | Self::Reconstruct | Self::FromBuffer | Self::Scalar | Self::Dtype
        )
    }

    /// Whether Python would make an instance of it without arguments (`NEWOBJ`).
    fn is_estimator(self) -> bool {
        matches!(self, Self::LinearClassifier | Self::StandardScaler)
    }
}

/// An inert piece of a pickle. Text and bytes stay in the file's buffer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Item<'a> {
    Null,
    Boolean(bool),
    Integer(i64),
    Float(f64),
    Text(&'a str),
    Bytes(&'a [u8]),
    List(Vec<ItemId>),
    Tuple(Vec<ItemId>),
    Dict(Vec<(ItemId, ItemId)>),
    Name(Name),
    /// What Python would make by calling `name`, and the state it would give it.
    Object {
        name: Name,
        arguments: ItemId,
        state: Option<ItemId>,
    },
}

impl Item<'_> {
    /// What it is, for messages.
    fn kind(&self) -> &'static str {
        match self {
            Self::Null => "None",
            Self::Boolean(_) => "a bool",
            Self::Integer(_) => "an int",
            Self::Float(_) => "a float",
            Self::Text(_) => "text",
            Self::Bytes(_) => "bytes",
            Self::List(_) => "a list",
            Self::Tuple(_) => "a tuple",
            Self::Dict(_) => "a dict",
            Self::Name(_) => "a class or function",
            Self::Object { .. } => "an object",
        }
    }
}

/// The items of a pickle, and which of them the file is.
#[derive(Debug)]
pub(crate) struct Pickle<'a> {
    items: Vec<Item<'a>>,
    root: ItemId,
}

/// The rest of a file.
struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: u64) -> Result<&'a [u8], Refusal> {
        let taken = usize::try_from(length)
            .ok()
            .and_then(|length| self.rest.split_at_checked(length));
        let (taken, rest) = taken.ok_or("it ends in the middle of an item")?;
        self.rest = rest;
        Ok(taken)
    }

    /// A little-endian number of `width` (at most 8) bytes.
    fn number(&mut self, width: u64) -> Result<u64, Refusal> {
        let bytes = self.take(width)?;
        Ok(bytes
            .iter()
            .rev()
            .fold(0, |number, byte| number << 8 | u64::from(*byte)))
    }

    /// The bytes after a length of `width` bytes.
    fn counted(&mut self, width: u64) -> Result<&'a [u8], Refusal> {
        let length = self.number(width)?;
        self.take(length)
    }

    fn text(&mut self, width: u64) -> Result<&'a str, Refusal> {
        std::str::from_utf8(self.counted(width)?)
            .map_err(|_| "it holds text that is not UTF-8".into())
    }

    /// The text up to the end of the line (protocols 2 and 3 name classes this way).
    fn line(&mut self) -> Result<&'a str, Refusal> {
        let length = self.rest.iter().position(|byte| *byte == b'\n');
        let length = length.ok_or("it ends in the middle of an item")?;
        let line = self.take(length as u64)?;
        self.take(1)?;
        std::str::from_utf8(line).map_err(|_| "it holds a name that is not UTF-8".into())
    }
}

/// The machine: the items made, and its stack, marks and memo of their numbers.
struct Machine<'a> {
    items: Vec<Item<'a>>,
    stack: Vec<ItemId>,
    marks: Vec<usize>,
    memo: HashMap<u64, ItemId>,
}

/// The most instructions a file may have, so that a file of one-byte ones cannot fill the
/// memory. A published model has a few per gene.
const MOST_INSTRUCTIONS: usize = 1 << 22;

const NO_ITEM: &str = "it uses an item it does not have";

impl<'a> Machine<'a> {
    fn push(&mut self, item: Item<'a>) {
        self.stack.push(self.items.len());
        self.items.push(item);
    }

    /// The top item, which must be above the last mark.
    fn pop(&mut self) -> Result<ItemId, Refusal> {
        if self.stack.len() <= self.marks.last().copied().unwrap_or(0) {
            return Err(NO_ITEM.into());
        }
        self.stack.pop().ok_or_else(|| NO_ITEM.into())
    }

    fn top(&self) -> Result<ItemId, Refusal> {
        self.stack.last().copied().ok_or_else(|| NO_ITEM.into())
    }

    /// The items above the last mark, which is removed.
    fn pop_mark(&mut self) -> Result<Vec<ItemId>, Refusal> {
        let mark = self.marks.pop().ok_or(NO_ITEM)?;
        Ok(self.stack.split_off(mark))
    }

    fn pop_text(&mut self) -> Result<&'a str, Refusal> {
        let id = self.pop()?;
        match self.items[id] {
            Item::Text(text) => Ok(text),
            _ => refuse("it names a class with something other than text"),
        }
    }

    fn push_name(&mut self, module: &str, name: &str) -> Result<(), Refusal> {
        let allowed = Name::allowed(module, name).ok_or_else(|| {
            format!(
                "it refers to {}, which a CellTypist model does not need; loading such a file \
                 with Python could run code",
                shown(&format!("{module}.{name}"))
            )
        })?;
        self.push(Item::Name(allowed));
        Ok(())
    }

    /// Note the call of the function (or class) and arguments on the stack.
    fn call(&mut self, may: fn(Name) -> bool) -> Result<(), Refusal> {
        let (arguments, function) = (self.pop()?, self.pop()?);
        match (&self.items[function], &self.items[arguments]) {
            (&Item::Name(name), Item::Tuple(_)) if may(name) => {
                self.push(Item::Object {
                    name,
                    arguments,
                    state: None,
                });
                Ok(())
            }
            _ => refuse("it calls something that is not one of numpy's array functions"),
        }
    }

    fn append(&mut self, new: &[ItemId]) -> Result<(), Refusal> {
        let list = self.top()?;
        match &mut self.items[list] {
            Item::List(items) => items.extend_from_slice(new),
            _ => return refuse("it appends to something that is not a list"),
        }
        Ok(())
    }

    fn set_items(&mut self, new: &[ItemId]) -> Result<(), Refusal> {
        let dict = self.top()?;
        match &mut self.items[dict] {
            Item::Dict(items) if new.len().is_multiple_of(2) => {
                items.extend(new.as_chunks().0.iter().map(|&[key, value]| (key, value)));
            }
            _ => return refuse("it sets keys of something that is not a dict"),
        }
        Ok(())
    }

    fn build(&mut self) -> Result<(), Refusal> {
        let given = self.pop()?;
        let object = self.top()?;
        match &mut self.items[object] {
            Item::Object { state, .. } if state.is_none() => *state = Some(given),
            _ => return refuse("it gives a state to something that takes none"),
        }
        Ok(())
    }

    fn recall(&mut self, key: u64) -> Result<(), Refusal> {
        let item = self.memo.get(&key).copied().ok_or(NO_ITEM)?;
        self.stack.push(item);
        Ok(())
    }

    fn remember(&mut self, key: u64) -> Result<(), Refusal> {
        let item = self.top()?;
        self.memo.insert(key, item);
        Ok(())
    }
}

/// A two's complement little-endian integer of `bytes`.
fn long(bytes: &[u8]) -> Result<i64, Refusal> {
    let mut wide = match bytes.last() {
        Some(last) if last & 0x80 != 0 => [0xff; 8],
        _ => [0; 8],
    };
    wide.get_mut(..bytes.len())
        .ok_or("it holds an integer of more than 64 bits")?
        .copy_from_slice(bytes);
    Ok(i64::from_le_bytes(wide))
}

/// `text` for a message: quoted, escaped and short.
pub(crate) fn shown(text: &str) -> String {
    const LONGEST: usize = 80;
    let mut short: String = text.chars().take(LONGEST).collect();
    if short.len() < text.len() {
        short.push_str("...");
    }
    format!("'{}'", short.escape_debug())
}

impl<'a> Pickle<'a> {
    /// The items of the pickle `file`.
    pub(crate) fn read(file: &'a [u8]) -> Result<Self, Refusal> {
        let mut reader = Reader { rest: file };
        let header = reader.take(2).ok();
        if !matches!(header, Some([0x80, 2..=5])) {
            return refuse("it is not a pickle file of protocol 2 to 5");
        }
        let mut machine = Machine {
            items: Vec::new(),
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
        };
        let mut n_instructions = 0;
        loop {
            n_instructions += 1;
            if n_instructions > MOST_INSTRUCTIONS {
                return refuse("it has more parts than any CellTypist model");
            }
            // The opcodes by their names in Python's `pickletools`.
            match reader.take(1)?[0] {
                // STOP
                b'.' => break,
                // FRAME: a length that only helps readers of slow files.
                0x95 => {
                    reader.take(8)?;
                }
                // MARK
                b'(' => machine.marks.push(machine.stack.len()),
                // NONE, NEWTRUE, NEWFALSE
                b'N' => machine.push(Item::Null),
                0x88 => machine.push(Item::Boolean(true)),
                0x89 => machine.push(Item::Boolean(false)),
                // BININT, BININT1, BININT2, LONG1
                b'J' => machine.push(Item::Integer(long(reader.take(4)?)?)),
                width @ (b'K' | b'M') => {
                    let number = reader.number(if width == b'K' { 1 } else { 2 })?;
                    machine.push(Item::Integer(number as i64));
                }
                0x8a => machine.push(Item::Integer(long(reader.counted(1)?)?)),
                // BINFLOAT: big-endian.
                b'G' => {
                    let bits = reader.number(8)?.swap_bytes();
                    machine.push(Item::Float(f64::from_bits(bits)));
                }
                // SHORT_BINUNICODE, BINUNICODE, BINUNICODE8
                0x8c => machine.push(Item::Text(reader.text(1)?)),
                b'X' => machine.push(Item::Text(reader.text(4)?)),
                0x8d => machine.push(Item::Text(reader.text(8)?)),
                // SHORT_BINBYTES, BINBYTES, then BINBYTES8 and BYTEARRAY8
                b'C' => machine.push(Item::Bytes(reader.counted(1)?)),
                b'B' => machine.push(Item::Bytes(reader.counted(4)?)),
                0x8e | 0x96 => machine.push(Item::Bytes(reader.counted(8)?)),
                // EMPTY_LIST, EMPTY_TUPLE, EMPTY_DICT
                b']' => machine.push(Item::List(Vec::new())),
                b')' => machine.push(Item::Tuple(Vec::new())),
                b'}' => machine.push(Item::Dict(Vec::new())),
                // TUPLE1, TUPLE2, TUPLE3, TUPLE
                size @ 0x85..=0x87 => {
                    let mut items = (0x85..=size)
                        .map(|_| machine.pop())
                        .collect::<Result<Vec<_>, _>>()?;
                    items.reverse();
                    machine.push(Item::Tuple(items));
                }
                b't' => {
                    let items = machine.pop_mark()?;
                    machine.push(Item::Tuple(items));
                }
                // APPEND, APPENDS, SETITEM, SETITEMS
                b'a' => {
                    let item = machine.pop()?;
                    machine.append(&[item])?;
                }
                b'e' => {
                    let items = machine.pop_mark()?;
                    machine.append(&items)?;
                }
                b's' => {
                    let (value, key) = (machine.pop()?, machine.pop()?);
                    machine.set_items(&[key, value])?;
                }
                b'u' => {
                    let items = machine.pop_mark()?;
                    machine.set_items(&items)?;
                }
                // BINPUT, LONG_BINPUT, MEMOIZE, BINGET, LONG_BINGET
                b'q' => machine.remember(reader.number(1)?)?,
                b'r' => machine.remember(reader.number(4)?)?,
                0x94 => machine.remember(machine.memo.len() as u64)?,
                b'h' => machine.recall(reader.number(1)?)?,
                b'j' => machine.recall(reader.number(4)?)?,
                // GLOBAL, STACK_GLOBAL: Python would import these.
                b'c' => {
                    let (module, name) = (reader.line()?, reader.line()?);
                    machine.push_name(module, name)?;
                }
                0x93 => {
                    let (name, module) = (machine.pop_text()?, machine.pop_text()?);
                    machine.push_name(module, name)?;
                }
                // REDUCE, NEWOBJ, BUILD: Python would call these.
                b'R' => machine.call(Name::is_function)?,
                0x81 => machine.call(Name::is_estimator)?,
                b'b' => machine.build()?,
                other => {
                    return refuse(format!(
                        "it holds the pickle instruction 0x{other:02x}, which a CellTypist model \
                         does not need"
                    ));
                }
            }
        }
        let root = machine.pop()?;
        if !machine.stack.is_empty() || !machine.marks.is_empty() {
            return refuse("it ends with items left over");
        }
        Ok(Self {
            items: machine.items,
            root,
        })
    }

    /// The item the file is.
    pub(crate) fn root(&self) -> ItemId {
        self.root
    }

    pub(crate) fn item(&self, id: ItemId) -> &Item<'a> {
        &self.items[id]
    }

    /// The value of `key` (`None` if it is not there) in the dict `dict`, `what` in messages.
    pub(crate) fn find(
        &self,
        dict: ItemId,
        key: &str,
        what: &str,
    ) -> Result<Option<ItemId>, Refusal> {
        let Item::Dict(items) = self.item(dict) else {
            return refuse(format!("{what} is {}, not a dict", self.item(dict).kind()));
        };
        let mut found = items
            .iter()
            .filter(|(name, _)| matches!(self.item(*name), Item::Text(text) if *text == key))
            .map(|(_, value)| *value);
        let value = found.next();
        if found.next().is_some() {
            return refuse(format!("{what} has '{key}' twice"));
        }
        Ok(value)
    }

    pub(crate) fn get(&self, dict: ItemId, key: &str, what: &str) -> Result<ItemId, Refusal> {
        self.find(dict, key, what)?
            .ok_or_else(|| format!("{what} has no '{key}'").into())
    }

    /// The attributes of the object `id`, which must be a `name`.
    pub(crate) fn attributes(&self, id: ItemId, name: Name, what: &str) -> Result<ItemId, Refusal> {
        match self.item(id) {
            Item::Object {
                name: found,
                state: Some(state),
                ..
            } if *found == name => Ok(*state),
            _ => refuse(format!(
                "{what} is not of the class it has in a CellTypist model"
            )),
        }
    }

    fn tuple(&self, id: ItemId, what: &str) -> Result<&[ItemId], Refusal> {
        match self.item(id) {
            Item::Tuple(items) => Ok(items),
            other => refuse(format!("{what} is {}, not a tuple", other.kind())),
        }
    }

    /// The numpy array `id`, `what` in messages.
    pub(crate) fn array(&self, id: ItemId, what: &str) -> Result<Array<'a, '_>, Refusal> {
        let refused = || Refusal(format!("{what} is not a numpy array"));
        let &Item::Object {
            name,
            arguments,
            state,
        } = self.item(id)
        else {
            return Err(refused());
        };
        let arguments = self.tuple(arguments, what)?;
        let (shape, dtype, by_column, data) = match (name, arguments, state) {
            (Name::Reconstruct, &[class, ..], Some(state)) => {
                let &[_, shape, dtype, by_column, data] = self.tuple(state, what)? else {
                    return Err(refused());
                };
                let &Item::Boolean(by_column) = self.item(by_column) else {
                    return Err(refused());
                };
                if *self.item(class) != Item::Name(Name::Array) {
                    return Err(refused());
                }
                (shape, dtype, by_column, data)
            }
            (Name::FromBuffer, &[data, dtype, shape, order], None) => {
                let by_column = match self.item(order) {
                    Item::Text("C") => false,
                    Item::Text("F") => true,
                    _ => return Err(refused()),
                };
                (shape, dtype, by_column, data)
            }
            _ => return Err(refused()),
        };
        let shape = self
            .tuple(shape, what)?
            .iter()
            .map(|&size| match self.item(size) {
                Item::Integer(size) => usize::try_from(*size).map_err(|_| refused()),
                _ => Err(refused()),
            })
            .collect::<Result<Vec<usize>, _>>()?;
        let length = shape
            .iter()
            .try_fold(1_usize, |length, size| length.checked_mul(*size))
            .ok_or_else(refused)?;
        let values = self.values(data, dtype, what)?;
        if values.len() != Some(length) {
            return refuse(format!(
                "{what} does not hold as many values as its shape says"
            ));
        }
        Ok(Array {
            shape,
            by_column,
            values,
        })
    }

    /// The values of an array from its bytes (or list of objects) and dtype.
    fn values(&self, data: ItemId, dtype: ItemId, what: &str) -> Result<Values<'a, '_>, Refusal> {
        let refused = || Refusal(format!("{what} has a dtype numpy does not write"));
        let &Item::Object {
            name: Name::Dtype,
            arguments,
            state: Some(state),
        } = self.item(dtype)
        else {
            return Err(refused());
        };
        let code = match self
            .tuple(arguments, what)?
            .first()
            .map(|&code| self.item(code))
        {
            Some(Item::Text(code)) => *code,
            _ => return Err(refused()),
        };
        let order = match self
            .tuple(state, what)?
            .get(1)
            .map(|&order| self.item(order))
        {
            Some(Item::Text(order)) => *order,
            _ => return Err(refused()),
        };
        let unsupported = || {
            Refusal(format!(
                "{what} has the numpy dtype {}, not little-endian floats or text",
                shown(&format!("{order}{code}"))
            ))
        };
        match (code.split_at_checked(1), order, self.item(data)) {
            (Some(("O", _)), "|", Item::List(items)) => Ok(Values::Objects(items)),
            (Some(("f", "8")), "<", Item::Bytes(bytes)) => Ok(Values::Float64(bytes)),
            (Some(("f", "4")), "<", Item::Bytes(bytes)) => Ok(Values::Float32(bytes)),
            (Some(("U", width)), "<", Item::Bytes(bytes)) => Ok(Values::Text {
                bytes,
                width: width
                    .parse::<usize>()
                    .ok()
                    .and_then(|width| width.checked_mul(4))
                    .filter(|width| *width > 0)
                    .ok_or_else(unsupported)?,
            }),
            _ => Err(unsupported()),
        }
    }

    /// The texts of the one-dimensional array `id`, no two of them the same. A repeated one
    /// is refused before it is copied: a small file can refer to a long text many times.
    pub(crate) fn distinct_texts(&self, id: ItemId, what: &str) -> Result<Vec<String>, Refusal> {
        let array = self.array(id, what)?;
        let not_text = || Refusal(format!("{what} does not hold text only"));
        let twice = |text: &str| Refusal(format!("{what} holds {} twice", shown(text)));
        if array.shape.len() != 1 {
            return refuse(format!(
                "{what} has {} dimensions, not 1",
                array.shape.len()
            ));
        }
        match array.values {
            Values::Objects(items) => {
                let mut seen = HashSet::new();
                items
                    .iter()
                    .map(|&item| match self.item(item) {
                        Item::Text(text) if seen.insert(*text) => Ok((*text).to_owned()),
                        Item::Text(text) => Err(twice(text)),
                        _ => Err(not_text()),
                    })
                    .collect()
            }
            Values::Text { bytes, width } => {
                let mut seen = HashSet::new();
                bytes
                    .chunks_exact(width)
                    .map(|text| {
                        let points = text
                            .as_chunks()
                            .0
                            .iter()
                            .map(|&point| u32::from_le_bytes(point));
                        let text: Option<String> = points.map(char::from_u32).collect();
                        // numpy fills a text up with NULs.
                        text.map(|text| text.trim_end_matches('\0').to_owned())
                            .ok_or_else(not_text)
                            .and_then(|text| {
                                if seen.insert(text.clone()) {
                                    Ok(text)
                                } else {
                                    Err(twice(&text))
                                }
                            })
                    })
                    .collect()
            }
            Values::Float64(_) | Values::Float32(_) => Err(not_text()),
        }
    }

    /// The finite numbers of the array `id` of the shape `expected`, row by row.
    pub(crate) fn floats(
        &self,
        id: ItemId,
        what: &str,
        expected: &[usize],
    ) -> Result<Vec<f64>, Refusal> {
        let array = self.array(id, what)?;
        // Before the loops over its rows: an array of 2^60 rows and no columns is empty.
        if array.shape != expected {
            return refuse(format!(
                "{what} has the shape {:?}, not {expected:?}",
                array.shape
            ));
        }
        let mut values: Vec<f64> = match array.values {
            Values::Float64(bytes) => bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|value| f64::from_le_bytes(*value))
                .collect(),
            Values::Float32(bytes) => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f64::from(f32::from_le_bytes(*value)))
                .collect(),
            Values::Objects(_) | Values::Text { .. } => {
                return refuse(format!("{what} does not hold floats"));
            }
        };
        if let Some(value) = values.iter().find(|value| !value.is_finite()) {
            return refuse(format!("{what} holds the value {value}"));
        }
        if let (true, &[rows, columns]) = (array.by_column, array.shape.as_slice()) {
            values = (0..rows)
                .flat_map(|row| (0..columns).map(move |column| column * rows + row))
                .map(|position| values[position])
                .collect();
        }
        Ok(values)
    }
}

/// A numpy array whose values are still as the file has them.
#[derive(Debug)]
pub(crate) struct Array<'a, 'p> {
    shape: Vec<usize>,
    /// Whether the values are stored column by column.
    by_column: bool,
    values: Values<'a, 'p>,
}

#[derive(Debug)]
enum Values<'a, 'p> {
    Objects(&'p [ItemId]),
    Float64(&'a [u8]),
    Float32(&'a [u8]),
    /// Texts of `width` bytes, 4 per character.
    Text {
        bytes: &'a [u8],
        width: usize,
    },
}

impl Values<'_, '_> {
    /// How many there are; `None` if the last one is cut off.
    fn len(&self) -> Option<usize> {
        let (bytes, width) = match self {
            Self::Objects(items) => return Some(items.len()),
            Self::Float64(bytes) => (bytes, 8),
            Self::Float32(bytes) => (bytes, 4),
            Self::Text { bytes, width } => (bytes, *width),
        };
        bytes
            .len()
            .is_multiple_of(width)
            .then(|| bytes.len() / width)
    }
}
