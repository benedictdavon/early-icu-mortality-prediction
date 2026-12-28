"""Aggregate ROC and precision-recall curves on a fixed grid.

`sklearn.metrics.roc_curve` returns one point per distinct score, so its raw
output steps once per patient. These helpers resample the curves on a fixed
grid, which keeps the shape of the curve but no per-patient steps. A grid point
can still imply a count of 1-9 patients, so `tools/make_figures.py` thins the
curves before they are published.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def _grid(n_points: int) -> np.ndarray:
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    return np.linspace(0.0, 1.0, int(n_points))


def summary_curves(y_true, p_pred, n_points: int = 101) -> dict:
    """ROC and precision-recall curves resampled on a fixed grid.

    ROC: true positive rate at each false positive rate on the grid (the highest
    rate reachable at that false positive rate). Precision-recall: interpolated
    precision at each recall on the grid, meaning the best precision at that
    recall or higher, the standard interpolation for PR curves.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_pred).astype(float)
    if len(y) != len(p):
        raise ValueError("y_true and p_pred must have the same length")
    if np.unique(y).size < 2:
        raise ValueError("curves need both outcome classes")
    grid = _grid(n_points)

    fpr, tpr, _ = roc_curve(y, p)
    roc_tpr = np.array([tpr[fpr <= x].max() for x in grid])

    precision, recall, _ = precision_recall_curve(y, p)
    pr_precision = np.array([precision[recall >= r].max() for r in grid])

    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "auc_roc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "roc": {"fpr": grid.round(4).tolist(), "tpr": roc_tpr.round(4).tolist()},
        "precision_recall": {
            "recall": grid.round(4).tolist(),
            "precision": pr_precision.round(4).tolist(),
        },
    }
