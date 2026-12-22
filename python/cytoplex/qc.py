"""``cytoplex.qc``: quality-control metrics as expressions (tasks 6.1, 6.13, 6.22).

What it does: re-exports the QC constructors of the extension. Five build a numeric
``CellExpr`` leaf (``total_counts``, ``features_detected``, ``total_counts_in``,
``percent_counts_in``, ``percent_counts_in_top_features``) and four a numeric
``FeatureExpr`` leaf (``cells_detected``, ``feature_total_counts``, ``feature_mean_counts``,
``percent_dropout``), each computed on read from a layer (so it never goes stale), for
``filter``, ``with_cells`` and ``with_features`` like any other expression. scanpy's
``log1p_`` columns are ``.log1p()`` on these. ``is_outlier`` flags the cells whose
value of a numeric cell expression lies more than so many median absolute deviations
from the median of their group (scater's ``isOutlier``), with one pass over the cells
for the medians.

What it does not: read data. The constructors live in this namespace, not at top
level, because ``cytoplex`` exports only what task 7.1 lists.
"""

from cytoplex._cytoplex import (
    cells_detected,
    feature_mean_counts,
    feature_total_counts,
    features_detected,
    is_outlier,
    percent_counts_in,
    percent_counts_in_top_features,
    percent_dropout,
    total_counts,
    total_counts_in,
)

__all__ = [
    "cells_detected",
    "feature_mean_counts",
    "feature_total_counts",
    "features_detected",
    "is_outlier",
    "percent_counts_in",
    "percent_counts_in_top_features",
    "percent_dropout",
    "total_counts",
    "total_counts_in",
]
