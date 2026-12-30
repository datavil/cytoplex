//! `AtlasSchema` JSON round trip (task 3.1): any schema serializes and parses back to
//! an equal value, and re-serializing gives the same bytes. Also checks the spec example
//! of format.md §8 parses and writes back byte for byte.

use cytoplex_core::{
    AtlasSchema, Axis, ColumnDtype, ColumnSchema, EmbeddingSchema, FloatDtype, GraphSchema,
    ImageDtype, ImageLibrarySchema, ImageSchema, LayerDtype, LayerSchema, Lineage, ModalityEntry,
    TableSchema, Tiling,
};
use proptest::prelude::*;

fn name() -> impl Strategy<Value = String> {
    // Any Unicode, quotes and escapes included: JSON must carry them exactly.
    "\\PC{0,8}"
}

fn column_dtype() -> impl Strategy<Value = ColumnDtype> {
    prop_oneof![
        Just(ColumnDtype::Boolean),
        Just(ColumnDtype::Int8),
        Just(ColumnDtype::Int16),
        Just(ColumnDtype::Int32),
        Just(ColumnDtype::Int64),
        Just(ColumnDtype::UInt8),
        Just(ColumnDtype::UInt16),
        Just(ColumnDtype::UInt32),
        Just(ColumnDtype::UInt64),
        Just(ColumnDtype::Float32),
        Just(ColumnDtype::Float64),
        Just(ColumnDtype::String),
        (any::<u64>(), any::<bool>()).prop_map(|(n_categories, ordered)| ColumnDtype::Enum {
            n_categories: Some(n_categories),
            ordered
        }),
    ]
}

fn table() -> impl Strategy<Value = TableSchema> {
    let lineage =
        proptest::option::of((name(), name()).prop_map(|(layer, node)| Lineage { layer, node }));
    proptest::collection::vec(
        (name(), column_dtype(), lineage, any::<bool>()).prop_map(
            |(name, dtype, lineage, from_cells)| ColumnSchema {
                name,
                dtype,
                lineage,
                from_cells,
            },
        ),
        0..4,
    )
    .prop_map(|columns| TableSchema { columns })
}

fn axis() -> impl Strategy<Value = Axis> {
    prop_oneof![Just(Axis::Cells), Just(Axis::Features)]
}

fn float_dtype() -> impl Strategy<Value = FloatDtype> {
    prop_oneof![Just(FloatDtype::Float32), Just(FloatDtype::Float64)]
}

fn layers() -> impl Strategy<Value = Vec<LayerSchema>> {
    let dtype = prop_oneof![Just(LayerDtype::Float32), Just(LayerDtype::Uint32)];
    proptest::collection::vec(
        (name(), dtype, any::<u64>()).prop_map(|(name, dtype, nnz)| LayerSchema {
            name,
            dtype,
            nnz,
        }),
        0..3,
    )
}

fn schema() -> impl Strategy<Value = AtlasSchema> {
    let embeddings = proptest::collection::vec(
        (name(), axis(), any::<u64>(), float_dtype()).prop_map(|(name, axis, width, dtype)| {
            EmbeddingSchema {
                name,
                axis,
                width,
                dtype,
            }
        }),
        0..3,
    );
    let graphs = proptest::collection::vec(
        (name(), axis(), float_dtype(), any::<u64>()).prop_map(|(name, axis, dtype, nnz)| {
            GraphSchema {
                name,
                axis,
                dtype,
                nnz,
            }
        }),
        0..3,
    );
    let modalities = proptest::collection::vec(
        (name(), any::<bool>()).prop_map(|(name, same_cells)| ModalityEntry { name, same_cells }),
        0..2,
    );
    let image = (name(), any::<bool>(), proptest::option::of(1_u64..5)).prop_map(
        |(name, float, channels)| ImageSchema {
            name,
            shape: [7, 9].into_iter().chain(channels).collect(),
            dtype: if float {
                ImageDtype::Float32
            } else {
                ImageDtype::Uint8
            },
        },
    );
    let images = proptest::collection::vec(
        (
            name(),
            proptest::option::of(name()),
            proptest::collection::vec(image, 0..3),
        )
            .prop_map(|(name, folder, images)| ImageLibrarySchema {
                name,
                folder,
                images,
            }),
        0..2,
    );
    (
        (any::<u64>(), any::<u64>(), any::<u64>(), any::<u64>()),
        (table(), table(), layers()),
        (embeddings, graphs, images, modalities),
    )
        .prop_map(
            |(
                (n_cells, n_features, cell_block_size, feature_block_size),
                (cells, features, layers),
                (embeddings, graphs, images, modalities),
            )| AtlasSchema {
                n_cells,
                n_features,
                tiling: Tiling {
                    cell_block_size,
                    feature_block_size,
                },
                cells,
                features,
                default_layer: layers.first().map(|layer| layer.name.clone()),
                layers,
                embeddings,
                graphs,
                images,
                modalities,
            },
        )
}

proptest! {
    #![proptest_config(crate::property_cases::config(256))]

    #[test]
    fn json_round_trip_is_exact(schema in schema()) {
        for text in [
            serde_json::to_string(&schema).unwrap(),
            serde_json::to_string_pretty(&schema).unwrap(),
        ] {
            let parsed: AtlasSchema = serde_json::from_str(&text).unwrap();
            prop_assert_eq!(&parsed, &schema);
            let again = if text.contains('\n') {
                serde_json::to_string_pretty(&parsed).unwrap()
            } else {
                serde_json::to_string(&parsed).unwrap()
            };
            prop_assert_eq!(again, text);
        }
    }
}

/// The example of format.md §8, pretty-printed as cytoplex-store writes it.
const SPEC_EXAMPLE: &str = r#"{
  "n_cells": 2700,
  "n_features": 32738,
  "tiling": {
    "cell_block_size": 4096,
    "feature_block_size": 1024
  },
  "cells": {
    "columns": [
      {
        "name": "cell_id",
        "dtype": "String"
      },
      {
        "name": "louvain",
        "dtype": "Enum",
        "n_categories": 3,
        "ordered": false
      },
      {
        "name": "n_features",
        "dtype": "UInt32",
        "lineage": {
          "layer": "counts",
          "node": "n3"
        }
      }
    ]
  },
  "features": {
    "columns": [
      {
        "name": "feature_id",
        "dtype": "String"
      },
      {
        "name": "symbol",
        "dtype": "Enum",
        "n_categories": 32738,
        "ordered": false
      }
    ]
  },
  "layers": [
    {
      "name": "counts",
      "dtype": "uint32",
      "nnz": 18446744073709551615
    }
  ],
  "embeddings": [
    {
      "name": "X_pca",
      "axis": "cells",
      "width": 50,
      "dtype": "float32"
    }
  ],
  "graphs": [
    {
      "name": "connectivities",
      "axis": "cells",
      "dtype": "float32",
      "nnz": 37134
    }
  ]
}"#;

#[test]
fn spec_example_round_trips_byte_for_byte() {
    let schema: AtlasSchema = serde_json::from_str(SPEC_EXAMPLE).unwrap();
    // nnz above 2^53 survives as u64 (format.md §8).
    assert_eq!(schema.layers[0].nnz, u64::MAX);
    assert_eq!(schema.embeddings[0].axis, Axis::Cells);
    assert_eq!(
        schema.cells.columns[2].lineage,
        Some(Lineage {
            layer: "counts".to_owned(),
            node: "n3".to_owned()
        })
    );
    assert!(schema.modalities.is_empty());
    assert_eq!(serde_json::to_string_pretty(&schema).unwrap(), SPEC_EXAMPLE);
}

#[test]
fn rejects_unknown_keys_wrong_types_and_missing_keys() {
    for (from, to, needle) in [
        (
            "\"n_features\": 32738,",
            "\"n_features\": 32738, \"extra\": 1,",
            "unknown field `extra`",
        ),
        ("\"n_features\": 32738,", "", "missing field `n_features`"),
        ("\"uint32\"", "\"int64\"", "unknown variant `int64`"),
        (
            "\"axis\": \"cells\",\n      \"width\"",
            "\"axis\": \"rows\",\n      \"width\"",
            "unknown variant `rows`",
        ),
        ("\"width\": 50", "\"width\": -1", "invalid value"),
        ("\"nnz\": 37134", "\"nnz\": 1.5", "invalid type"),
        (
            "\"feature_block_size\": 1024",
            "\"feature_block_size\": 1024, \"x\": 0",
            "unknown field `x`",
        ),
    ] {
        assert!(SPEC_EXAMPLE.contains(from), "{from}");
        let text = SPEC_EXAMPLE.replacen(from, to, 1);
        let error = serde_json::from_str::<AtlasSchema>(&text)
            .unwrap_err()
            .to_string();
        assert!(error.contains(needle), "{to}: {error}");
    }
}
