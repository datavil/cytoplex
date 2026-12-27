"""CellTypist model files for tests (issue #38, plan task 6.27).

What it does: downloads two of the published models once into the gitignored cache of the
fixtures and checks their SHA-256; and writes small models as celltypist's ``Model.write``
does, without scikit-learn.

What it does not: load a pickle. Tests that need celltypist's own result load the two
published files with celltypist, after the check of their SHA-256.
"""

import hashlib
import pickle
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Literal
from unittest.mock import patch

import numpy as np
from numpy.typing import ArrayLike

from fixtures.pbmc import CACHE_DIR

ModelName = Literal["Immune_All_Low", "Healthy_COVID19_PBMC"]

_URL = "https://celltypist.cog.sanger.ac.uk/models/"
_MODELS: dict[ModelName, tuple[str, str]] = {
    "Immune_All_Low": (
        "Pan_Immune_CellTypist/v2/Immune_All_Low.pkl",
        "290874d35dac039d4c9218c343fde4aac1077709b72a331ce7266f6828c36502",
    ),
    "Healthy_COVID19_PBMC": (
        "COVID19_PBMC_Haniffa/v1/Healthy_COVID19_PBMC.pkl",
        "1eee68d23b4ac0f6999a0a92d6c950d671f31fcdb003ce0760c580b0bd6a3b79",
    ),
}


def fetch_model(name: ModelName, cache_dir: Path = CACHE_DIR) -> Path:
    """Return the path of a published model, downloaded on first use and verified.

    Raises
    ------
    ValueError
        If the file has another SHA-256 than expected.
    urllib.error.URLError
        If the download fails.
    """
    source, expected = _MODELS[name]
    path = cache_dir / f"{name}.pkl"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            _URL + source, headers={"User-Agent": "cytoplex-test-fixtures"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
        partial = path.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"fetch_model: {path} has SHA-256 {actual}, not {expected}.")
    return path


def model_bytes(
    cell_types: Sequence[str],
    features: Sequence[str],
    coefficients: ArrayLike,
    intercepts: ArrayLike,
    *,
    means: ArrayLike | None = None,
    scales: ArrayLike | None = None,
    protocol: int = 4,
    dtype: Literal["O", "U"] = "O",
    order: Literal["C", "F"] = "C",
) -> bytes:
    """A model pickle; ``means=None`` for a scaler without them, ``scales`` 1 by default."""
    classifier, scaler = _stand_ins()
    model: object = classifier()
    scaling: object = scaler()
    vars(model).update(
        C=1.0,
        class_weight=None,
        classes_=np.array(cell_types, dtype=dtype),
        coef_=np.array(coefficients, dtype=np.float32, order=order),
        intercept_=np.array(intercepts, dtype=np.float64),
        features=np.array(features, dtype=dtype),
        n_features_in_=len(features),
        solver="lbfgs",
    )
    n_seen = np.int64(100)
    vars(scaling).update(
        with_mean=means is not None,
        with_std=True,
        mean_=None if means is None else np.array(means, dtype=np.float64),
        scale_=np.ones(len(features))
        if scales is None
        else np.array(scales, dtype=np.float64),
        n_samples_seen_=n_seen,
    )
    names = {
        classifier.__module__: classifier,
        scaler.__module__: scaler,
    }
    modules: dict[str, ModuleType] = {}
    for name, stand_in in names.items():
        # The packages above it too, for platforms without scikit-learn.
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            package = ".".join(parts[:end])
            modules.setdefault(package, ModuleType(package))
        setattr(modules[name], stand_in.__name__, stand_in)
    content = {
        "Model": model,
        "Scaler_": scaling,
        "description": {"date": "", "details": "a test", "number_celltypes": 2},
    }
    # pickle finds a class by its module's name when it writes it.
    with patch.dict(sys.modules, modules):
        return pickle.dumps(content, protocol=protocol)


def _stand_ins() -> tuple[type, type]:
    """Empty classes under the names of scikit-learn's."""
    return (
        type(
            "LogisticRegression", (), {"__module__": "sklearn.linear_model._logistic"}
        ),
        type("StandardScaler", (), {"__module__": "sklearn.preprocessing._data"}),
    )
