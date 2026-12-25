//! Read a CellTypist model file without unpickling it (issue #38, plan 6.27).
//!
//! CellTypist distributes its models as pickles of a dict: `Model` (a scikit-learn
//! `LogisticRegression` or `SGDClassifier` with the genes as `features`), `Scaler_` (a
//! `StandardScaler`) and `description`.
//!
//! Does: take the numbers and names a prediction needs out of the inert items of
//! `pickle_data.rs`, and check that they fit each other.
//! Does not: run anything in the file, or apply the model (cytoplex-exec's `annotate.rs`).

use std::fs::File;
use std::io::Read;
use std::path::Path;

use cytoplex_error::CytoplexError;

use crate::pickle_data::{Item, Name, Pickle, Refusal, refuse};

/// The largest file read. The published models have at most some tens of megabytes.
const LARGEST_FILE: u64 = 256 << 20;

/// What a CellTypist model predicts with.
#[derive(Debug, Clone, PartialEq)]
pub struct CellTypistModel {
    /// The cell types, in the order of the scores.
    pub cell_types: Vec<String>,
    /// The genes, as the model names them (symbols in the published models).
    pub features: Vec<String>,
    /// What is taken from each gene's value, before the division by `scales`.
    pub means: Vec<f64>,
    /// What each gene's value is divided by.
    pub scales: Vec<f64>,
    /// A weight per score and gene, score by score. One score per cell type; a model of two
    /// cell types has only the second one's.
    pub coefficients: Vec<f64>,
    /// What is added to each score.
    pub intercepts: Vec<f64>,
}

impl CellTypistModel {
    /// The model in the file `path`, for the argument `parameter` of `function`.
    ///
    /// # Errors
    /// `CP-E215` if the file cannot be read, is not such a pickle, or holds anything a
    /// CellTypist model does not need.
    pub fn read(function: &str, parameter: &str, path: &Path) -> Result<Self, CytoplexError> {
        read_file(path)
            .and_then(|file| Self::from_pickle(&file))
            .map_err(|Refusal(problem)| CytoplexError::InvalidArgument {
                function: function.to_owned(),
                parameter: parameter.to_owned(),
                value: format!("'{}'", path.display()),
                problem,
                accepted: "the path of a CellTypist model file (.pkl), as celltypist downloads \
                           or writes it"
                    .to_owned(),
            })
    }

    fn from_pickle(file: &[u8]) -> Result<Self, Refusal> {
        let pickle = Pickle::read(file)?;
        let root = pickle.root();
        let classifier = pickle.get(root, "Model", "the file")?;
        let classifier = pickle.attributes(classifier, Name::LinearClassifier, "'Model'")?;
        let scaler = pickle.get(root, "Scaler_", "the file")?;
        let scaler = pickle.attributes(scaler, Name::StandardScaler, "'Scaler_'")?;
        let of_model = |name: &str| pickle.get(classifier, name, "the classifier");
        let of_scaler = |name: &str| pickle.get(scaler, name, "the scaler");

        let cell_types = pickle.distinct_texts(of_model("classes_")?, "'classes_'")?;
        let features = pickle.distinct_texts(of_model("features")?, "'features'")?;
        let n_scores = match cell_types.len() {
            0 | 1 => return refuse("it has fewer than two cell types"),
            2 => 1,
            n_types => n_types,
        };
        let n_features = features.len();
        let coefficients = pickle.floats(of_model("coef_")?, "'coef_'", &[n_scores, n_features])?;
        let intercepts = pickle.floats(of_model("intercept_")?, "'intercept_'", &[n_scores])?;
        let scales = pickle.floats(of_scaler("scale_")?, "'scale_'", &[n_features])?;
        if scales.iter().any(|scale| *scale <= 0.0) {
            return refuse("'scale_' holds a value that is not positive");
        }
        let means = match pickle.item(of_scaler("with_mean")?) {
            Item::Boolean(true) => pickle.floats(of_scaler("mean_")?, "'mean_'", &[n_features])?,
            Item::Boolean(false) => vec![0.0; n_features],
            _ => return refuse("'with_mean' is not a bool"),
        };
        Ok(Self {
            cell_types,
            features,
            means,
            scales,
            coefficients,
            intercepts,
        })
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>, Refusal> {
    let unreadable = |error: std::io::Error| Refusal(format!("the file cannot be read: {error}"));
    if path.is_dir() {
        return refuse("it is a folder");
    }
    let file = File::open(path).map_err(unreadable)?;
    let mut bytes = Vec::new();
    file.take(LARGEST_FILE + 1)
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    if bytes.len() as u64 > LARGEST_FILE {
        return refuse("the file is larger than 256 MB, which no CellTypist model is");
    }
    Ok(bytes)
}
