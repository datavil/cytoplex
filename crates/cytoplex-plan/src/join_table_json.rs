//! The columns of `join_cells` and `join_features` in the plan JSON (issue #21).
//!
//! Does: write a joined column as its name, its dtype (as `schema.json` names it), its
//! categories if it is an `Enum`, and one value per ID: `null`, a boolean, a number
//! (a `Float32` as the `Float64` equal to it), or the category's position. A float that is
//! not finite is `"NaN"`, `"inf"` or `"-inf"`, as in expressions. Read it back.
//! Does not: check values against the dtype's range or the categories
//! ([`crate::Plan::join_table`] does).

use cytoplex_core::{Axis, ColumnDtype};
use serde::{Deserialize, Serialize};

use crate::join_table::{JoinTable, JoinedColumn, JoinedValues};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct JoinedColumnJson {
    name: String,
    dtype: JoinedDtype,
    /// Exactly when `dtype` is `Enum`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    categories: Option<Vec<String>>,
    values: Vec<Option<JoinedValue>>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum JoinedDtype {
    Boolean,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Enum,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
enum JoinedValue {
    Boolean(bool),
    Unsigned(u64),
    Integer(i64),
    Float(f64),
    NotFinite(NotFinite),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum NotFinite {
    #[serde(rename = "NaN")]
    NaN,
    #[serde(rename = "inf")]
    Infinity,
    #[serde(rename = "-inf")]
    MinusInfinity,
}

impl JoinedValue {
    fn of_float(value: f64) -> Self {
        if value.is_finite() {
            Self::Float(value)
        } else if value.is_nan() {
            Self::NotFinite(NotFinite::NaN)
        } else if value > 0.0 {
            Self::NotFinite(NotFinite::Infinity)
        } else {
            Self::NotFinite(NotFinite::MinusInfinity)
        }
    }

    fn boolean(self) -> Option<bool> {
        match self {
            Self::Boolean(value) => Some(value),
            _ => None,
        }
    }

    fn integer(self) -> Option<i64> {
        match self {
            Self::Unsigned(value) => i64::try_from(value).ok(),
            Self::Integer(value) => Some(value),
            _ => None,
        }
    }

    fn unsigned(self) -> Option<u64> {
        match self {
            Self::Unsigned(value) => Some(value),
            _ => None,
        }
    }

    fn code(self) -> Option<u32> {
        self.unsigned().and_then(|value| u32::try_from(value).ok())
    }

    /// A whole number in a float column (cytoplex writes `1.0`) is the nearest float.
    #[allow(clippy::cast_precision_loss)]
    fn float(self) -> Option<f64> {
        Some(match self {
            Self::Boolean(_) => return None,
            Self::Unsigned(value) => value as f64,
            Self::Integer(value) => value as f64,
            Self::Float(value) => value,
            Self::NotFinite(NotFinite::NaN) => f64::NAN,
            Self::NotFinite(NotFinite::Infinity) => f64::INFINITY,
            Self::NotFinite(NotFinite::MinusInfinity) => f64::NEG_INFINITY,
        })
    }
}

impl JoinedDtype {
    fn of(dtype: ColumnDtype) -> Self {
        match dtype {
            ColumnDtype::Boolean => Self::Boolean,
            ColumnDtype::Int8 => Self::Int8,
            ColumnDtype::Int16 => Self::Int16,
            ColumnDtype::Int32 => Self::Int32,
            ColumnDtype::Int64 => Self::Int64,
            ColumnDtype::UInt8 => Self::UInt8,
            ColumnDtype::UInt16 => Self::UInt16,
            ColumnDtype::UInt32 => Self::UInt32,
            ColumnDtype::UInt64 => Self::UInt64,
            ColumnDtype::Float32 => Self::Float32,
            ColumnDtype::Float64 => Self::Float64,
            // `Plan::join_table` accepts no `String` column.
            ColumnDtype::String | ColumnDtype::Enum { .. } => Self::Enum,
        }
    }
}

impl JoinedColumnJson {
    pub(crate) fn of(column: &JoinedColumn) -> Self {
        fn all<T: Copy>(
            values: &[Option<T>],
            write: impl Fn(T) -> JoinedValue,
        ) -> Vec<Option<JoinedValue>> {
            values.iter().map(|value| value.map(&write)).collect()
        }
        let (categories, values) = match &column.values {
            JoinedValues::Boolean(values) => (None, all(values, JoinedValue::Boolean)),
            JoinedValues::Integer(values) => (None, all(values, JoinedValue::Integer)),
            JoinedValues::Unsigned(values) => (None, all(values, JoinedValue::Unsigned)),
            JoinedValues::Float(values) => (None, all(values, JoinedValue::of_float)),
            JoinedValues::Enum { categories, codes } => (
                Some(categories.clone()),
                all(codes, |code| JoinedValue::Unsigned(u64::from(code))),
            ),
        };
        Self {
            name: column.name.clone(),
            dtype: JoinedDtype::of(column.dtype),
            categories,
            values,
        }
    }

    /// The column, or the key that is wrong and why.
    fn read(self) -> Result<JoinedColumn, (&'static str, String)> {
        use JoinedDtype as D;
        let Self {
            name,
            dtype,
            categories,
            values,
        } = self;
        let all = |kind: &str, row: usize| {
            (
                "values",
                format!("value {row} of column '{name}' is not {kind}, as its dtype says"),
            )
        };
        fn read<T>(
            values: Vec<Option<JoinedValue>>,
            value: impl Fn(JoinedValue) -> Option<T>,
        ) -> Result<Vec<Option<T>>, usize> {
            values
                .into_iter()
                .enumerate()
                .map(|(row, found)| match found {
                    None => Ok(None),
                    Some(found) => value(found).map(Some).ok_or(row),
                })
                .collect()
        }
        if categories.is_some() != matches!(dtype, D::Enum) {
            return Err((
                "categories",
                format!("column '{name}' must have 'categories' exactly when its dtype is Enum"),
            ));
        }
        let (dtype, values) = match dtype {
            D::Boolean => (
                ColumnDtype::Boolean,
                JoinedValues::Boolean(
                    read(values, JoinedValue::boolean).map_err(|row| all("a boolean", row))?,
                ),
            ),
            D::Int8 | D::Int16 | D::Int32 | D::Int64 => (
                match dtype {
                    D::Int8 => ColumnDtype::Int8,
                    D::Int16 => ColumnDtype::Int16,
                    D::Int32 => ColumnDtype::Int32,
                    _ => ColumnDtype::Int64,
                },
                JoinedValues::Integer(
                    read(values, JoinedValue::integer).map_err(|row| all("an integer", row))?,
                ),
            ),
            D::UInt8 | D::UInt16 | D::UInt32 | D::UInt64 => (
                match dtype {
                    D::UInt8 => ColumnDtype::UInt8,
                    D::UInt16 => ColumnDtype::UInt16,
                    D::UInt32 => ColumnDtype::UInt32,
                    _ => ColumnDtype::UInt64,
                },
                JoinedValues::Unsigned(
                    read(values, JoinedValue::unsigned)
                        .map_err(|row| all("a non-negative integer", row))?,
                ),
            ),
            D::Float32 | D::Float64 => (
                match dtype {
                    D::Float32 => ColumnDtype::Float32,
                    _ => ColumnDtype::Float64,
                },
                JoinedValues::Float(
                    read(values, JoinedValue::float).map_err(|row| all("a number", row))?,
                ),
            ),
            D::Enum => {
                let categories = categories.unwrap_or_default();
                (
                    ColumnDtype::Enum {
                        n_categories: Some(categories.len() as u64),
                        ordered: false,
                    },
                    JoinedValues::Enum {
                        categories,
                        codes: read(values, JoinedValue::code)
                            .map_err(|row| all("a category's position", row))?,
                    },
                )
            }
        };
        Ok(JoinedColumn {
            name,
            dtype,
            values,
        })
    }
}

/// The join of `ids` and `columns`, or the JSON Pointer (below the step) of what is wrong
/// and why.
pub(crate) fn read_join(
    axis: Axis,
    ids: Vec<String>,
    columns: Vec<JoinedColumnJson>,
) -> Result<JoinTable, (String, String)> {
    let columns = columns
        .into_iter()
        .enumerate()
        .map(|(index, column)| {
            column
                .read()
                .map_err(|(key, problem)| (format!("/columns/{index}/{key}"), problem))
        })
        .collect::<Result<_, _>>()?;
    Ok(JoinTable::new(axis, ids, columns))
}
