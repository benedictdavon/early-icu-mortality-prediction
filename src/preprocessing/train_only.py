"""Train-only learned preprocessing for the corrected benchmark path.

`TrainOnlyFeaturePipeline` takes extracted features after the shared split and
fits every learned statistic on training rows only. Validation and test rows
are only transformed with what was learned on training rows.

Preprocessing scope of `enhanced_preprocess_pipeline`, the retired course script
`src/data_preprocessing.py` (see git tag `legacy-pipeline`).
(a) = deterministic, label-free, row-wise: output for a row depends only on that
row's values and fixed constants or column names. (b) = learned or label-dependent:
uses column statistics, all-row medians/quantiles/modes/skew/order, or the target.

| Step | Function (module) | Class | Reason |
| --- | --- | --- | --- |
| 1 | load_data | n/a | I/O |
| 2 | extract_temporal_features | b | Reference timestamp chosen by column minimum |
| 3 | remove_irrelevant_columns | a | Column-name rule only |
| 4 | analyze_missingness | n/a | Report that feeds step 6 |
| 5 | label_gender | b | Map is row-wise, but gender is filled with the column mode |
| 6 | handle_missing_data | b | Drops by all-row missingness; median or MICE imputation |
| 7 | clean_clinical_measurements | b | Fixed-limit clipping is row-wise; glucose, creatinine, bilirubin and hemoglobin unit detection uses column medians |
| 8 | identify_critical_values | a | Fixed thresholds per row |
| 9 | identify_and_handle_outliers (outliers.py) | b | 1st and 99th percentile winsorizing for columns with abs(skew) > 2 |
| 10 | transform_skewed_features | b | Column skew decides which columns get log1p |
| 11 | create_clinical_derived_features | b | Height unit inferred from column median; the flags, shock index and deltas are row-wise |
| 12 | add_advanced_clinical_features | a | Per-row ratios, thresholds and sums |
| 13 | add_temporal_trends | a | Per-row min/max arithmetic (mutates its input, so the pipeline copies first) |
| 14 | add_polynomial_features | a | Per-row squares and distances to fixed normals |
| 15 | verify_feature_scaling | b | RobustScaler fitted on all rows |
| 16 | remove_redundant_features (validation.py) | a | Fixed column-name pair; no statistics |
| 17 | remove_low_variance_features | b | Variance computed over all rows |
| 18 | evaluate_vital_sign_predictive_power | b | Label-dependent correlations (diagnostic only) |
| 19 | optimize_features_for_* / select_features | b | Label-dependent selection; the tree path also drops names containing `id`, `hour`, `day` |
| 20 | restore_critical_features | b | Restores columns from all-row medians and modes |
| 21 | handle_date_columns | b | Name rules plus date detection on the first five values (order-dependent) |
| 22 | standardize_features | b | RobustScaler fitted on all rows |
| 23 | save_processed_data | n/a | I/O |
| 24 | generate_preprocessing_report | n/a | Report only |

Only the row-wise steps in `ROW_WISE_STEPS` run on any split. The corrected
suite runs none by default, so the benchmark keeps the extracted feature list.
The learned pieces (datetime-column drop, optional clip bounds, optional
low-variance removal, and optional supervised selection) are fitted on training
rows only. Training rows are sorted by a content hash before fitting, so the
result does not depend on input row order.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import (
    add_advanced_clinical_features,
    add_polynomial_features,
    add_temporal_trends,
    identify_critical_values,
)

SELECTION_METHODS = ("none", "xgboost", "logistic")


def _one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _simple_imputer(strategy: str) -> SimpleImputer:
    try:
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    except TypeError:
        return SimpleImputer(strategy=strategy)


def fit_feature_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Fit imputation/encoding on training features only."""
    numeric_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [col for col in X_train.columns if col not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "numeric",
                Pipeline([("imputer", _simple_imputer(strategy="median"))]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", _simple_imputer(strategy="most_frequent")),
                        ("encoder", _one_hot_encoder()),
                    ]
                ),
                categorical_cols,
            )
        )

    if not transformers:
        raise ValueError("No feature columns available after leakage guards")

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.fit(X_train)
    return preprocessor


class TrainOnlyPreprocessor(BaseEstimator, TransformerMixin):
    """Sklearn step that fits imputation and encoding on whatever rows it receives.

    Placed after `TrainOnlyFeaturePipeline` inside a `Pipeline`, so that during
    cross-validated tuning it is refit on each training fold. Column lists are
    read from the rows at `fit` time, not fixed beforehand.
    """

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        self.preprocessor_ = fit_feature_preprocessor(X)
        return self

    def transform(self, X):
        if not hasattr(self, "preprocessor_"):
            raise RuntimeError("TrainOnlyPreprocessor must be fitted before use")
        return self.preprocessor_.transform(X)

# Deterministic per-row steps from the enhanced pipeline that are safe on any split.
ROW_WISE_STEPS = {
    "add_advanced_clinical_features": add_advanced_clinical_features,
    "add_polynomial_features": add_polynomial_features,
    "add_temporal_trends": add_temporal_trends,
    "identify_critical_values": identify_critical_values,
}

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}")
_DATETIME_FRACTION = 0.9
_XGBOOST_PARAMS = {"n_estimators": 100, "learning_rate": 0.1, "eval_metric": "logloss"}


def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series))


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric columns excluding booleans, matching the old variance filter."""
    return [
        col
        for col in frame.columns
        if _is_numeric(frame[col]) and not pd.api.types.is_bool_dtype(frame[col])
    ]


def _datetime_columns(frame: pd.DataFrame) -> list[str]:
    found = []
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            found.append(col)
            continue
        if _is_numeric(series):
            continue
        non_null = series.dropna().astype(str)
        if len(non_null) and non_null.str.match(_DATE_PATTERN).mean() >= _DATETIME_FRACTION:
            found.append(col)
    return found


def _low_variance_columns(frame: pd.DataFrame, threshold: float) -> list[str]:
    """Columns whose population variance (median-filled) is at most `threshold`."""
    dropped = []
    for col in _numeric_columns(frame):
        values = frame[col]
        if values.notna().sum() == 0:
            dropped.append(col)
            continue
        filled = values.fillna(values.median())
        if filled.var(ddof=0) <= threshold:
            dropped.append(col)
    return dropped


def _canonical_order(frame: pd.DataFrame, y: np.ndarray | None) -> np.ndarray:
    """Row order that depends on row content, not on input position."""
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    if y is None:
        return np.argsort(hashes, kind="mergesort")
    return np.lexsort((y, hashes))


def _importance_scores(
    numeric: pd.DataFrame, y: np.ndarray, method: str, random_state: int
) -> dict[str, float]:
    matrix = numeric.astype(float)
    if method == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(random_state=random_state, **_XGBOOST_PARAMS)
        model.fit(matrix, y)
        values = np.asarray(model.feature_importances_, dtype=float)
    elif method == "logistic":
        filled = matrix.fillna(matrix.median()).fillna(0.0)
        scaled = StandardScaler().fit_transform(filled)
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        model.fit(scaled, y)
        values = np.abs(model.coef_).ravel()
    else:
        raise ValueError(f"unknown selection method: {method}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{method} selection produced non-finite importances")
    return {col: float(value) for col, value in zip(matrix.columns, values)}


class TrainOnlyFeaturePipeline(BaseEstimator, TransformerMixin):
    """Fit learned preprocessing on training rows, then apply it to any split.

    Subclasses sklearn's BaseEstimator so it can be cloned inside a `Pipeline`
    passed to `RandomizedSearchCV`; every constructor argument is stored under
    its own name.

    Parameters
    ----------
    row_wise_steps : names from `ROW_WISE_STEPS`, applied before the fitted steps.
    drop_datetime_columns : drop columns whose training values look like timestamps.
    clip_quantiles : optional (low, high) quantiles; training values set the bounds.
    low_variance_threshold : drop numeric columns with population variance at or
        below this value (median-filled, as in the enhanced pipeline).
    selection : "none", "xgboost" (gain importance) or "logistic" (|coef| of a
        standardized, class-balanced L2 logistic regression). Uses training labels.
    max_features : budget for numeric candidates when selection is enabled.
        Categorical columns are always kept and do not count against the budget.

    Fitted attributes
    -----------------
    input_columns_, n_fit_rows_, dropped_datetime_columns_, clip_bounds_,
    dropped_low_variance_, candidate_features_, always_kept_, feature_scores_,
    selected_features_.
    """

    def __init__(
        self,
        row_wise_steps: Sequence[str] = (),
        *,
        drop_datetime_columns: bool = True,
        clip_quantiles: tuple[float, float] | None = None,
        low_variance_threshold: float | None = None,
        selection: str = "none",
        max_features: int | None = None,
        random_state: int = 42,
    ):
        unknown = [step for step in row_wise_steps if step not in ROW_WISE_STEPS]
        if unknown:
            raise ValueError(f"unknown row-wise steps: {unknown}; known: {sorted(ROW_WISE_STEPS)}")
        if selection not in SELECTION_METHODS:
            raise ValueError(f"selection must be one of {SELECTION_METHODS}, got {selection!r}")
        if selection != "none" and (max_features is None or int(max_features) < 1):
            raise ValueError("feature selection needs --max-features of at least 1")
        if clip_quantiles is not None:
            low, high = clip_quantiles
            if not 0 <= low < high <= 1:
                raise ValueError("clip_quantiles must satisfy 0 <= low < high <= 1")

        self.row_wise_steps = tuple(row_wise_steps)
        self.drop_datetime_columns = drop_datetime_columns
        self.clip_quantiles = clip_quantiles
        self.low_variance_threshold = low_variance_threshold
        self.selection = selection
        self.max_features = None if max_features is None else int(max_features)
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        y_arr = None
        if self.selection != "none":
            if y is None:
                raise ValueError("feature selection needs training labels `y`")
            y_arr = np.asarray(y).astype(int)
            if len(y_arr) != len(X):
                raise ValueError("y must have one label per row of X")
            if not set(np.unique(y_arr)) <= {0, 1}:
                raise ValueError("training labels must be binary 0/1")

        frame = self._apply_row_wise(X)
        order = _canonical_order(frame, y_arr)
        frame = frame.iloc[order]
        if y_arr is not None:
            y_arr = y_arr[order]

        self.input_columns_ = list(X.columns)
        self.n_fit_rows_ = int(len(frame))

        self.dropped_datetime_columns_ = (
            _datetime_columns(frame) if self.drop_datetime_columns else []
        )
        frame = frame.drop(columns=self.dropped_datetime_columns_)

        self.clip_bounds_ = {}
        if self.clip_quantiles is not None:
            low, high = self.clip_quantiles
            for col in _numeric_columns(frame):
                low_value = frame[col].quantile(low)
                high_value = frame[col].quantile(high)
                if pd.notna(low_value) and pd.notna(high_value):
                    self.clip_bounds_[col] = (float(low_value), float(high_value))
            frame = self._clip(frame)

        self.dropped_low_variance_ = []
        if self.low_variance_threshold is not None:
            self.dropped_low_variance_ = _low_variance_columns(
                frame, self.low_variance_threshold
            )
            frame = frame.drop(columns=self.dropped_low_variance_)

        self.candidate_features_ = list(frame.columns)
        self.always_kept_ = [col for col in frame.columns if not _is_numeric(frame[col])]
        self.feature_scores_ = {}
        if self.selection == "none":
            self.selected_features_ = list(frame.columns)
        else:
            numeric = [col for col in frame.columns if col not in self.always_kept_]
            if numeric:
                self.feature_scores_ = _importance_scores(
                    frame[numeric], y_arr, self.selection, self.random_state
                )
            ranked = sorted(numeric, key=lambda col: (-self.feature_scores_[col], col))
            keep = set(ranked[: self.max_features])
            self.selected_features_ = [
                col for col in frame.columns if col in keep or col in self.always_kept_
            ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        frame = self._apply_row_wise(X)
        frame = frame.drop(
            columns=[col for col in self.dropped_datetime_columns_ if col in frame.columns]
        )
        frame = self._clip(frame)
        frame = frame.drop(
            columns=[col for col in self.dropped_low_variance_ if col in frame.columns]
        )
        missing = [col for col in self.selected_features_ if col not in frame.columns]
        if missing:
            raise ValueError(f"input is missing fitted features: {missing}")
        return frame.loc[:, self.selected_features_].copy()

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def preprocessing_scope(self) -> dict:
        """Describe which steps ran and which of them used training labels."""
        learned = []
        if self.drop_datetime_columns:
            learned.append("datetime_column_drop")
        if self.clip_quantiles is not None:
            learned.append("clip_quantiles")
        if self.low_variance_threshold is not None:
            learned.append("low_variance_removal")
        label_dependent = [] if self.selection == "none" else [f"selection:{self.selection}"]
        return {
            "row_wise_steps": list(self.row_wise_steps),
            "learned_on_training_rows": learned,
            "label_dependent_steps": label_dependent,
            "fit_rows": getattr(self, "n_fit_rows_", None),
        }

    def summary(self) -> dict:
        """JSON-ready record of what was learned, for status files."""
        self._check_fitted()
        return {
            "method": self.selection,
            "max_features": self.max_features,
            "random_state": self.random_state,
            "fit_rows": self.n_fit_rows_,
            "input_feature_count": len(self.input_columns_),
            "candidate_feature_count": len(self.candidate_features_),
            "selected_feature_count": len(self.selected_features_),
            "selected_features": list(self.selected_features_),
            "always_kept_categorical": list(self.always_kept_),
            "dropped_datetime_columns": list(self.dropped_datetime_columns_),
            "dropped_low_variance": list(self.dropped_low_variance_),
            "clip_bounds": {
                col: [float(low), float(high)] for col, (low, high) in self.clip_bounds_.items()
            },
            "feature_scores": {col: float(v) for col, v in self.feature_scores_.items()},
            "preprocessing_scope": self.preprocessing_scope(),
        }

    def _apply_row_wise(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        for name in self.row_wise_steps:
            frame = ROW_WISE_STEPS[name](frame)
        return frame

    def _clip(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.clip_bounds_:
            return frame
        frame = frame.copy()
        for col, (low, high) in self.clip_bounds_.items():
            if col in frame.columns:
                frame[col] = frame[col].clip(low, high)
        return frame

    def _check_fitted(self) -> None:
        if not hasattr(self, "selected_features_"):
            raise RuntimeError("TrainOnlyFeaturePipeline must be fitted before use")
