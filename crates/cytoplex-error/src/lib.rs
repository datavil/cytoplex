//! cytoplex-error: every cytoplex error, one enum generated from `errors.toml` (task 8.1, R10).
//!
//! Does: define [`CytoplexError`] with one variant per registered `CP-Exxx` code, each
//! with structured fields, a message (`Display`), a fix hint and a docs link. Every
//! cytoplex crate depends on this crate and returns `CytoplexError` across its boundary.
//! Does not: convert to Python (that is `cytoplex-py`) or hold any other logic.
//!
//! `registry.rs` is generated: edit `errors.toml` and run
//! `uv run python scripts/error_registry.py`.
#![forbid(unsafe_code)]

// Generated code is left as the generator writes it, so `--check` stays exact.
#[rustfmt::skip]
mod registry;

pub use registry::CytoplexError;

/// The value of one structured error field, for conversion to Python (cytoplex-py).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldValue {
    /// A `str` field.
    Str(String),
    /// An `int` field (non-negative).
    Int(u64),
    /// A `list[str]` field.
    StrList(Vec<String>),
}

/// Render a list as `'a', 'b', 'c'`, the way every error message shows lists. A
/// `...` after other items, the mark of a shortened list, is not quoted.
pub fn quoted_list(items: &[String]) -> String {
    items
        .iter()
        .enumerate()
        .map(|(position, item)| {
            if item == "..." && position > 0 && position + 1 == items.len() {
                item.clone()
            } else {
                format!("'{item}'")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Render close matches as `; did you mean 'a', 'b'?`, or as nothing when there are
/// none (task 8.2). Messages place it right after the unknown name's sentence.
pub fn did_you_mean(suggestions: &[String]) -> String {
    if suggestions.is_empty() {
        String::new()
    } else {
        format!("; did you mean {}?", quoted_list(suggestions))
    }
}

#[cfg(test)]
mod tests {
    use super::{CytoplexError, FieldValue, did_you_mean, quoted_list};
    use std::collections::HashSet;

    #[test]
    fn examples_cover_every_code_once_in_order() {
        let codes: Vec<&str> = CytoplexError::examples()
            .iter()
            .map(CytoplexError::code)
            .collect();
        assert_eq!(codes, CytoplexError::CODES);
        assert_eq!(codes.iter().collect::<HashSet<_>>().len(), codes.len());
    }

    #[test]
    fn display_starts_with_the_code() {
        for error in CytoplexError::examples() {
            let text = error.to_string();
            assert!(text.starts_with(&format!("{}: ", error.code())), "{text}");
            assert!(!error.hint().is_empty());
            let anchor = format!("#{}", error.code().to_lowercase());
            assert!(error.docs_url().ends_with(&anchor));
        }
    }

    #[test]
    fn ambiguous_name_says_what_and_how_to_fix() {
        let error = CytoplexError::AmbiguousName {
            name: "CD3".to_owned(),
            candidates: vec!["log1p:CD3".to_owned(), "meta:CD3".to_owned()],
        };
        assert_eq!(error.code(), "CP-E201");
        assert_eq!(error.python_class(), "ResolutionError");
        assert_eq!(
            error.to_string(),
            "CP-E201: ambiguous name 'CD3': it matches 'log1p:CD3', 'meta:CD3'"
        );
        assert_eq!(
            error.hint(),
            "pass one full name instead, one of 'log1p:CD3', 'meta:CD3'; where two share a \
             full name, use cell_column(...) or feature_column(...), col(..., layer=...), or \
             cell_embedding(...) or feature_embedding(...)"
        );
        assert_eq!(
            error.fields(),
            vec![
                ("name", FieldValue::Str("CD3".to_owned())),
                (
                    "candidates",
                    FieldValue::StrList(vec!["log1p:CD3".to_owned(), "meta:CD3".to_owned()])
                ),
            ]
        );
    }

    #[test]
    fn int_fields_render_plainly() {
        let error = CytoplexError::MemoryLimit {
            required_bytes: 10,
            limit_bytes: 4,
        };
        assert_eq!(
            error.to_string(),
            "CP-E401: the plan needs at least 10 bytes but memory_limit is 4 bytes"
        );
        assert!(error.hint().contains("at least 10 bytes"));
        assert_eq!(error.fields()[1], ("limit_bytes", FieldValue::Int(4)));
    }

    #[test]
    fn suggestions_render_only_when_there_are_some() {
        assert_eq!(did_you_mean(&[]), "");
        assert_eq!(
            did_you_mean(&["CD3E".to_owned(), "CD3D".to_owned()]),
            "; did you mean 'CD3E', 'CD3D'?"
        );
        let error = CytoplexError::MissingMember {
            kind: "layer".to_owned(),
            name: "count".to_owned(),
            store: "pbmc.cpx".to_owned(),
            suggestions: Box::new(["counts".to_owned()]),
        };
        assert_eq!(
            error.to_string(),
            "CP-E109: no layer named 'count' in the store at 'pbmc.cpx'; did you mean 'counts'?"
        );
        let error = CytoplexError::MissingMember {
            kind: "layer".to_owned(),
            name: "x".to_owned(),
            store: "pbmc.cpx".to_owned(),
            suggestions: Box::default(),
        };
        assert_eq!(
            error.to_string(),
            "CP-E109: no layer named 'x' in the store at 'pbmc.cpx'"
        );
        assert_eq!(
            error.fields()[3],
            ("suggestions", FieldValue::StrList(Vec::new()))
        );
    }

    #[test]
    fn quoted_list_handles_empty_and_single() {
        assert_eq!(quoted_list(&[]), "");
        assert_eq!(quoted_list(&["a".to_owned()]), "'a'");
        assert_eq!(quoted_list(&["a".to_owned(), "...".to_owned()]), "'a', ...");
        // Not the mark: an item of that name.
        assert_eq!(quoted_list(&["...".to_owned()]), "'...'");
        assert_eq!(
            quoted_list(&["...".to_owned(), "a".to_owned()]),
            "'...', 'a'"
        );
    }
}
