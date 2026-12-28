"""MIMIC-only benchmark under shared-input spec v2 (protocol: docs/shared_input_benchmark_protocol.md).

Three recipes read the same eligible-event table through the spec's builders:

* ``LogisticRecipe``  - tabular summaries, median imputation + scaling, C chosen by inner CV.
* ``XGBoostRecipe``   - the same tabular columns with NaN kept, early stopping on the calibration set.
* ``MAFNetRecipe``    - the ordered grid, its observation mask, elapsed time rebuilt from the
                        mask, and the profile's static columns. Reuses the repo architecture and
                        training steps with fresh weights; the count input is zero (spec excludes counts).

Every recipe fits on a *fit* set and uses a separate *calibration* set for early stopping and
Platt scaling. ``Ensemble`` averages calibrated probabilities over seeds. Nothing here reads
the historical test split or eICU outcomes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation.calibration import (
    PlattScaler, calibration_intercept_slope, probabilities_to_logits, quantile_calibration_curve,
)

from . import shared_inputs as si

REPO = Path(__file__).resolve().parents[2]
SEEDS = (1, 2, 3)
FOLD_SEED = 20261129
FINAL_INNER_SEED = 20261229
N_OUTER = 3
N_INNER = 5
LR_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
BIN_HOURS = 0.25
WINDOW_HOURS = 6.0
DELTA_CLIP_HOURS = 6.0
COUNT_CLIP = 10.0
MIN_CELL = 10


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

def outer_folds(y, groups, *, n_splits: int = N_OUTER, seed: int = FOLD_SEED) -> np.ndarray:
    """Fold number (0..n-1) per row: grouped by patient, stratified by label."""
    y = np.asarray(y).astype(int)
    fold = np.full(len(y), -1, dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        fold[test] = k
    assert (fold >= 0).all()
    return fold


def inner_split(idx, y, groups, *, seed: int, n_splits: int = N_INNER):
    """(fit_idx, cal_idx): the first inner test part (~1/n_splits) is the calibration set."""
    idx = np.asarray(idx)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_pos, cal_pos = next(iter(cv.split(np.zeros(len(idx)), y[idx], groups[idx])))
    return np.sort(idx[fit_pos]), np.sort(idx[cal_pos])


def assert_disjoint(groups, **parts) -> dict:
    """Assert the named index sets share no patient; return their sizes."""
    groups = np.asarray(groups)
    sets = {k: set(groups[np.asarray(v)]) for k, v in parts.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if sets[a] & sets[b]:
                raise AssertionError(f"patients shared between {a} and {b}")
    return {k: int(len(v)) for k, v in parts.items()}


def index_hash(stay_ids, labels) -> str:
    """Order-independent hash of a (stay_id, role) assignment."""
    pairs = sorted(zip(map(int, stay_ids), map(str, labels)))
    return hashlib.sha256("".join(f"{s},{r}\n" for s, r in pairs).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Inputs from the shared builders
# ---------------------------------------------------------------------------

def delta_from_mask(mask: np.ndarray, *, bin_hours: float = BIN_HOURS, window_hours: float = WINDOW_HOURS):
    """Hours since the channel was last observed, the recurrence of build_15min_temporal_tensors:
    0 at an observed step, +bin_hours per unobserved step after one, window_hours before the first."""
    m = np.asarray(mask) > 0
    t = np.arange(m.shape[1]).reshape(1, -1, 1)
    last = np.maximum.accumulate(np.where(m, t, -1), axis=1)
    return np.where(last >= 0, (t - last) * bin_hours, window_hours).astype("float32")


def grid_bundle(values: np.ndarray, mask: np.ndarray, stay_ids, channels) -> dict:
    """Raw MAFNet temporal bundle from the spec grid. Missing values are 0; counts are 0."""
    x = np.where(mask > 0, np.nan_to_num(values, nan=0.0), 0.0).astype("float32")
    return {"stay_ids": np.asarray(stay_ids), "channels": list(channels), "x_temporal": x,
            "mask_temporal": mask.astype("float32"), "delta_temporal": delta_from_mask(mask),
            "count_temporal": np.zeros_like(x), "bin_minutes": int(BIN_HOURS * 60),
            "window_hours": WINDOW_HOURS}


@dataclass
class ProfileInputs:
    """Model inputs for one profile, aligned to ``stay_ids``."""

    profile: str
    stay_ids: np.ndarray
    tabular: pd.DataFrame          # spec tabular columns, NaN kept
    static_columns: list           # static values + observed indicators (MAFNet static branch)
    values: np.ndarray             # (n, 24, C) spec grid, NaN when unobserved
    mask: np.ndarray
    channels: list

    def subset(self, idx):
        idx = np.asarray(idx)
        return ProfileInputs(self.profile, self.stay_ids[idx], self.tabular.iloc[idx], self.static_columns,
                             self.values[idx], self.mask[idx], self.channels)


def build_inputs(events: pd.DataFrame, static: pd.DataFrame, spec: dict, profile: str, stay_ids) -> ProfileInputs:
    """Tabular summaries and temporal grid for one profile from one event table."""
    names = si.feature_names(spec, profile)
    stay_ids = np.asarray(stay_ids)
    ev = events.loc[events.channel.isin(names["temporal"])]
    if not set(ev.channel.unique()) <= set(names["temporal"]):
        raise AssertionError("event channels outside the profile")
    st = static.reindex(stay_ids)
    tab = si.tabular_features(ev, st, spec, profile)
    if list(tab.columns) != names["tabular"]:
        raise AssertionError("tabular columns differ from the spec order")
    values, mask = si.temporal_steps(ev, stay_ids, spec, profile)
    static_cols = list(names["static"]) + [f"{s}__observed" for s in names["static"]]
    return ProfileInputs(profile, stay_ids, tab, static_cols, values, mask, list(names["temporal"]))


def input_audit(inputs: ProfileInputs, spec: dict) -> dict:
    """Checks that the model inputs are exactly the spec's (names, order, shapes, exclusions)."""
    names = si.feature_names(spec, inputs.profile)
    excluded = {e["name"] for e in spec["exclusions"]}
    tokens = set(inputs.channels) | {c.split("__")[0] for c in inputs.tabular.columns}
    tab_obs = inputs.tabular[[f"{c}__observed" for c in inputs.channels]].to_numpy().sum(axis=0)
    grid_obs = inputs.mask.max(axis=1).sum(axis=0)
    return {
        "tabular_shape": list(inputs.tabular.shape),
        "temporal_shape": list(inputs.values.shape[1:]),
        "tabular_columns_match_spec": list(inputs.tabular.columns) == names["tabular"],
        "temporal_channels_match_spec": inputs.channels == names["temporal"],
        "temporal_channel_order_sha256": hashlib.sha256("\n".join(inputs.channels).encode()).hexdigest(),
        "tabular_column_order_sha256": hashlib.sha256("\n".join(inputs.tabular.columns).encode()).hexdigest(),
        "static_branch_columns": inputs.static_columns,
        "excluded_inputs_present": sorted(tokens & excluded),
        "lactate_present": any("lactate" in t for t in tokens),
        "mask_equals_nonmissing": bool(np.array_equal(inputs.mask > 0, ~np.isnan(inputs.values))),
        "same_observations_tabular_vs_temporal": bool(np.array_equal(tab_obs, grid_obs)),
    }


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------

def _platt(logits, y) -> PlattScaler:
    return PlattScaler(fit_split="calibration").fit(np.asarray(logits, dtype=float), np.asarray(y).astype(int))


class LogisticRecipe:
    name = "logistic"
    stochastic = False

    def __init__(self, seed: int = 0, c_grid=LR_C_GRID):
        self.seed, self.c_grid = seed, tuple(c_grid)

    @staticmethod
    def _pipe(C):
        return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("scale", StandardScaler()),
                         ("model", LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=5000))])

    def fit(self, fit: ProfileInputs, y_fit, groups_fit, cal: ProfileInputs, y_cal):
        X, y = fit.tabular.to_numpy(), np.asarray(y_fit).astype(int)
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=FOLD_SEED)
        folds = list(cv.split(X, y, groups_fit))
        self.cv_ap_ = {}
        for C in self.c_grid:
            aps = []
            for tr, te in folds:
                p = self._pipe(C).fit(X[tr], y[tr]).decision_function(X[te])
                aps.append(average_precision_score(y[te], p))
            self.cv_ap_[C] = float(np.mean(aps))
        self.C_ = max(self.c_grid, key=lambda c: (self.cv_ap_[c], -c))   # ties -> stronger penalty
        self.pipe_ = self._pipe(self.C_).fit(X, y)
        self.platt_ = _platt(self.pipe_.decision_function(cal.tabular.to_numpy()), y_cal)
        self.columns_ = list(fit.tabular.columns)
        return self

    def logits(self, inputs: ProfileInputs):
        return self.pipe_.decision_function(inputs.tabular[self.columns_].to_numpy())

    def predict_proba(self, inputs: ProfileInputs):
        return self.platt_.predict_proba(self.logits(inputs))

    def info(self):
        return {"C": self.C_, "inner_cv_ap": {str(k): v for k, v in self.cv_ap_.items()}}

    def save(self, d: Path):
        joblib.dump({"pipe": self.pipe_, "platt": self.platt_, "C": self.C_, "cv": self.cv_ap_,
                     "columns": self.columns_}, d / "logistic.joblib")

    @classmethod
    def load(cls, d: Path, seed: int = 0):
        obj = cls(seed)
        z = joblib.load(d / "logistic.joblib")
        obj.pipe_, obj.platt_, obj.C_, obj.cv_ap_, obj.columns_ = z["pipe"], z["platt"], z["C"], z["cv"], z["columns"]
        return obj


def xgboost_params() -> dict:
    cfg = yaml.safe_load((REPO / "configs/models/xgboost.yaml").read_text(encoding="utf-8"))["model"]["params"]
    return dict(cfg)


class XGBoostRecipe:
    name = "xgboost"
    stochastic = True

    def __init__(self, seed: int, n_jobs: int = 8):
        self.seed, self.n_jobs = seed, n_jobs

    def fit(self, fit: ProfileInputs, y_fit, groups_fit, cal: ProfileInputs, y_cal):
        from xgboost import XGBClassifier
        y = np.asarray(y_fit).astype(int)
        params = xgboost_params()
        rounds = params.pop("early_stopping_rounds", 50)
        params.pop("n_jobs", None)
        params.update(scale_pos_weight=float((y == 0).sum() / max((y == 1).sum(), 1)), random_state=self.seed,
                      n_jobs=self.n_jobs, verbosity=0, early_stopping_rounds=rounds, device="cpu")
        self.model_ = XGBClassifier(**params)
        self.model_.fit(fit.tabular.to_numpy(), y, eval_set=[(cal.tabular.to_numpy(), np.asarray(y_cal).astype(int))],
                        verbose=False)
        self.best_iteration_ = int(self.model_.best_iteration)
        self.columns_ = list(fit.tabular.columns)
        self.platt_ = _platt(self.logits(cal), y_cal)
        return self

    def logits(self, inputs: ProfileInputs):
        return self.model_.predict(inputs.tabular[self.columns_].to_numpy(), output_margin=True,
                                   iteration_range=(0, self.best_iteration_ + 1))

    def predict_proba(self, inputs: ProfileInputs):
        return self.platt_.predict_proba(self.logits(inputs))

    def info(self):
        return {"best_iteration": self.best_iteration_}

    def set_threads(self, n: int):
        self.model_.set_params(n_jobs=n)

    def save(self, d: Path):
        self.model_.save_model(d / f"xgboost_seed{self.seed}.json")
        joblib.dump({"platt": self.platt_, "best_iteration": self.best_iteration_, "columns": self.columns_},
                    d / f"xgboost_seed{self.seed}.joblib")

    @classmethod
    def load(cls, d: Path, seed: int):
        from xgboost import XGBClassifier
        obj = cls(seed, n_jobs=1)
        obj.model_ = XGBClassifier()
        obj.model_.load_model(d / f"xgboost_seed{seed}.json")
        z = joblib.load(d / f"xgboost_seed{seed}.joblib")
        obj.platt_, obj.best_iteration_, obj.columns_ = z["platt"], z["best_iteration"], z["columns"]
        return obj


def mafnet_config(overrides: dict | None = None) -> dict:
    """configs/mafnet.yaml with the repo's MAFNet-T+S branch flags (aggregate branch off)."""
    from experiments.run_mafnet_ablations import MAFNET_ABLATIONS
    cfg = yaml.safe_load((REPO / "configs/mafnet.yaml").read_text(encoding="utf-8"))
    for section, values in MAFNET_ABLATIONS["MAFNet-T+S"].items():
        cfg.setdefault(section, {}).update(values)
    for section, values in (overrides or {}).items():
        cfg.setdefault(section, {}).update(values)
    return cfg


class MAFNetRecipe:
    """MAFNet-T+S on the spec grid. Same architecture and training steps as train_mafnet_from_bundle."""

    name = "mafnet"
    stochastic = True

    def __init__(self, seed: int, device: str = "cpu", config_overrides: dict | None = None, log=None):
        self.seed, self.device = seed, device
        self.cfg = mafnet_config(config_overrides)
        self.log = log or (lambda *_: None)

    # -- preprocessing ------------------------------------------------------
    def _static(self, inputs: ProfileInputs):
        return self.static_pre_.transform(inputs.tabular[self.static_columns_].to_numpy()).astype("float32")

    def _bundle(self, inputs: ProfileInputs) -> dict:
        raw = grid_bundle(inputs.values, inputs.mask, inputs.stay_ids, inputs.channels)
        return self.normalizer_.transform_bundle(raw, delta_clip_hours=DELTA_CLIP_HOURS, count_clip=COUNT_CLIP)

    def _dataset(self, inputs: ProfileInputs, y=None):
        from data.temporal_dataset import TemporalFusionDataset
        y = np.zeros(len(inputs.stay_ids)) if y is None else np.asarray(y)
        return TemporalFusionDataset(self._bundle(inputs), y=y, x_static=self._static(inputs), x_aggregate=None)

    def fit(self, fit: ProfileInputs, y_fit, groups_fit, cal: ProfileInputs, y_cal):
        import torch
        from features.temporal_tensor_builder import TemporalTensorNormalizer
        from training.callbacks import EarlyStopping
        from training.losses import MAFNetLossConfig, TemporalTiming, compute_pos_weight
        from training.train_mafnet import (
            _build_mafnet_model, _loader, _probability_metrics, _temporal_aux_parameters,
            predict_logits, pretrain_mafnet_one_epoch, train_mafnet_one_epoch,
        )

        cfg, tr, lc = self.cfg, self.cfg["training"], self.cfg["loss"]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.channels_ = list(fit.channels)
        self.static_columns_ = list(fit.static_columns)
        self.static_pre_ = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                     ("scale", StandardScaler())]).fit(fit.tabular[self.static_columns_].to_numpy())
        self.normalizer_ = TemporalTensorNormalizer(clip_value=float(cfg["data"].get("value_clip_z", 5.0))).fit(
            np.where(fit.mask > 0, np.nan_to_num(fit.values), 0.0), fit.mask)
        timing = TemporalTiming(bin_hours=BIN_HOURS, window_hours=WINDOW_HOURS, delta_clip_hours=DELTA_CLIP_HOURS)
        train_ds, cal_ds = self._dataset(fit, y_fit), self._dataset(cal, y_cal)
        bs = int(tr.get("batch_size", 256))
        train_loader = _loader(train_ds, batch_size=bs, shuffle=True, seed=self.seed)
        cal_loader = _loader(cal_ds, batch_size=bs, shuffle=False, seed=self.seed)
        model = _build_mafnet_model(cfg, train_ds[0], device=self.device)
        clip = float(tr.get("gradient_clip_norm", 1.0))
        history = []
        pre_opt = torch.optim.AdamW(_temporal_aux_parameters(model), lr=float(tr["pretrain_lr"]),
                                    weight_decay=float(tr["weight_decay"]))
        for epoch in range(int(tr.get("pretrain_epochs", 20))):
            losses = pretrain_mafnet_one_epoch(model, train_loader, pre_opt, temporal_timing=timing, device=self.device,
                                               mask_rate=float(lc["random_observed_mask_rate"]), lambda_mask=0.10,
                                               gradient_clip_norm=clip)
            history.append({"stage": "pretrain", "epoch": epoch + 1, **losses})
        loss_config = MAFNetLossConfig(lambda_recon=float(lc["lambda_recon"]), lambda_mask=float(lc["lambda_mask"]),
                                       random_observed_mask_rate=float(lc["random_observed_mask_rate"]))
        pos_weight = compute_pos_weight(train_ds.y)
        opt = torch.optim.AdamW(model.parameters(), lr=float(tr["finetune_lr"]), weight_decay=float(tr["weight_decay"]))
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=float(tr["scheduler_factor"]),
                                                           patience=int(tr["scheduler_patience"]),
                                                           min_lr=float(tr["min_lr"]))
        stopper = EarlyStopping(mode="max", patience=int(tr["early_stopping_patience"]))
        best, best_state, best_epoch = -math.inf, None, 0
        for epoch in range(1, int(tr["max_epochs"]) + 1):
            losses = train_mafnet_one_epoch(model, train_loader, opt, temporal_timing=timing, device=self.device,
                                            pos_weight=pos_weight, loss_config=loss_config, gradient_clip_norm=clip)
            y_c, logit_c = predict_logits(model, cal_loader, device=self.device)
            ap = _probability_metrics(y_c, 1 / (1 + np.exp(-logit_c)))["average_precision"]
            sched.step(ap)
            history.append({"stage": "finetune", "epoch": epoch, "loss": losses["loss"], "calibration_set_ap": ap})
            if ap > best:
                best, best_epoch = float(ap), epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if stopper.step(ap):
                break
        model.load_state_dict(best_state)
        self.model_ = model.to("cpu").eval()
        self.device = "cpu"
        self.best_epoch_, self.best_cal_ap_, self.epochs_run_ = best_epoch, best, epoch
        self.history_ = history
        self.platt_ = _platt(self.logits(cal), y_cal)
        return self

    def logits(self, inputs: ProfileInputs):
        import torch
        from training.train_mafnet import forward_batch
        ds = self._dataset(inputs)
        batch = {"x_temporal": ds.x_temporal, "mask_temporal": ds.mask_temporal, "delta_temporal": ds.delta_temporal,
                 "count_temporal": ds.count_temporal, "x_static": ds.x_static, "x_aggregate": ds.x_aggregate}
        out = []
        with torch.no_grad():
            for s in range(0, len(ds), 1024):
                out.append(forward_batch(self.model_, {k: v[s:s + 1024] for k, v in batch.items()})["mortality_logit"]
                           .reshape(-1).numpy())
        return np.concatenate(out).astype(float)

    def predict_proba(self, inputs: ProfileInputs):
        return self.platt_.predict_proba(self.logits(inputs))

    def info(self):
        return {"best_epoch": self.best_epoch_, "epochs_run": self.epochs_run_,
                "calibration_set_ap_at_best_epoch": self.best_cal_ap_,
                "n_parameters": int(sum(p.numel() for p in self.model_.parameters()))}

    def save(self, d: Path):
        import torch
        torch.save({"state_dict": self.model_.state_dict(), "config": self.cfg}, d / f"mafnet_seed{self.seed}.pt")
        joblib.dump({"static_pre": self.static_pre_, "normalizer": self.normalizer_, "platt": self.platt_,
                     "channels": self.channels_, "static_columns": self.static_columns_,
                     "info": self.info(), "n_static": len(self.static_columns_)}, d / f"mafnet_seed{self.seed}.joblib")

    @classmethod
    def load(cls, d: Path, seed: int):
        import torch
        from models.mafnet import MAFNet  # noqa: F401  (architecture import)
        from training.train_mafnet import _build_mafnet_model
        ck = torch.load(d / f"mafnet_seed{seed}.pt", map_location="cpu", weights_only=False)
        z = joblib.load(d / f"mafnet_seed{seed}.joblib")
        obj = cls(seed, device="cpu")
        obj.cfg = ck["config"]
        obj.static_pre_, obj.normalizer_, obj.platt_ = z["static_pre"], z["normalizer"], z["platt"]
        obj.channels_, obj.static_columns_ = z["channels"], z["static_columns"]
        n_c = len(obj.channels_)
        sample = {"x_temporal": torch.zeros(24, n_c), "x_static": torch.zeros(z["n_static"]), "x_aggregate": torch.zeros(0)}
        obj.model_ = _build_mafnet_model(obj.cfg, sample, device="cpu")
        obj.model_.load_state_dict(ck["state_dict"])
        obj.model_.eval()
        i = z["info"]
        obj.best_epoch_, obj.epochs_run_, obj.best_cal_ap_ = i["best_epoch"], i["epochs_run"], i["calibration_set_ap_at_best_epoch"]
        return obj


RECIPES = {"logistic": LogisticRecipe, "xgboost": XGBoostRecipe, "mafnet": MAFNetRecipe}


class Ensemble:
    """Seed ensemble: mean of calibrated probabilities. A deterministic recipe has one member."""

    def __init__(self, members: list):
        self.members = members

    def predict_proba(self, inputs: ProfileInputs):
        return np.mean([m.predict_proba(inputs) for m in self.members], axis=0)

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        for m in self.members:
            m.save(d)
        (d / "members.json").write_text(json.dumps({"model": self.members[0].name,
                                                    "seeds": [m.seed for m in self.members]}), encoding="utf-8")

    @classmethod
    def load(cls, d: Path):
        meta = json.loads((d / "members.json").read_text(encoding="utf-8"))
        return cls([RECIPES[meta["model"]].load(d, s) for s in meta["seeds"]])


def seeds_for(model: str):
    return SEEDS if RECIPES[model].stochastic else (0,)


# ---------------------------------------------------------------------------
# Metrics, bootstrap and the decision rule
# ---------------------------------------------------------------------------

def metrics(y, p) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(float)
    curve = quantile_calibration_curve(y, p, n_bins=10, min_bin_size=MIN_CELL)
    ece = float(sum(r["n"] * abs(r["mean_predicted_probability"] - r["observed_event_rate"]) for r in curve) / len(y))
    return {"n": int(len(y)), "deaths": int(y.sum()), "prevalence": float(y.mean()),
            "ap": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
            "brier": float(np.mean((p - y) ** 2)), **calibration_intercept_slope(y, p),
            "ece_equal_count_10": ece, "mean_predicted": float(p.mean()),
            "min_calibration_bin_n": int(min(r["n"] for r in curve))}


def bootstrap_indices(groups, *, n_boot: int = 1000, seed: int = FOLD_SEED):
    """Patient-level resamples (whole groups) shared by every comparison."""
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        g = rng.integers(0, len(sizes), len(sizes))
        if (sizes == 1).all():
            out.append(order[g])
        else:
            out.append(np.concatenate([order[starts[k]:starts[k] + sizes[k]] for k in g]))
    return out


def bootstrap_ap(y, preds: dict, resamples) -> dict:
    """{name: array of AP over resamples} using the same resamples for every prediction."""
    y = np.asarray(y).astype(int)
    return {k: np.array([average_precision_score(y[i], np.asarray(p)[i]) for i in resamples]) for k, p in preds.items()}


def paired(a_name, b_name, y, preds, boot) -> dict:
    est = average_precision_score(y, preds[a_name]) - average_precision_score(y, preds[b_name])
    d = boot[a_name] - boot[b_name]
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"a": a_name, "b": b_name, "ap_difference": float(est), "ci95": [float(lo), float(hi)],
            "excludes_zero": bool(lo > 0 or hi < 0), "n_boot": int(len(d))}


def decide(results: dict, comparisons: dict, latency: dict) -> dict:
    """Apply the prespecified rule. results[model][profile] -> metrics; comparisons keyed 'a|b|profile'."""
    p = "primary"
    tab = {m: results[m][p]["ap"] for m in ("logistic", "xgboost")}
    t_star = max(tab, key=tab.get)
    c = comparisons[f"mafnet|{t_star}|{p}"]
    ap_rule = c["ap_difference"] >= 0.01 and c["ci95"][0] > 0
    slope = results["mafnet"][p]["calibration_slope"]
    guards = {"calibration_slope_in_0.8_1.2": bool(0.8 <= slope <= 1.2),
              "p95_latency_le_1000ms": bool(latency["mafnet"][p]["end_to_end_ms"]["p95"] <= 1000)}
    steps = {"t_star": t_star, "mafnet_vs_t_star": c, "ap_rule_passed": bool(ap_rule), "mafnet_guards": guards}
    if ap_rule and all(guards.values()):
        selected, why = "mafnet", "MAFNet met the AP rule and both guards"
    else:
        xl = comparisons[f"xgboost|logistic|{p}"]
        steps["xgboost_vs_logistic"] = xl
        if xl["excludes_zero"]:
            selected, why = t_star, "MAFNet did not meet the rule; T* has the higher primary AP and the XGBoost-logistic interval excludes zero"
        else:
            b = {m: results[m][p]["brier"] for m in ("logistic", "xgboost")}
            steps["brier"] = b
            if abs(b["logistic"] - b["xgboost"]) >= 0.001:
                selected = min(b, key=b.get)
                why = "MAFNet did not meet the rule; XGBoost-logistic AP interval includes zero, lower OOF Brier wins"
            else:
                lat = {m: latency[m][p]["end_to_end_ms"]["p95"] for m in ("logistic", "xgboost")}
                steps["p95_latency_ms"] = lat
                selected = min(lat, key=lat.get)
                why = "MAFNet did not meet the rule; AP interval includes zero and Brier within 0.001, lower p95 latency wins"
        if ap_rule and not all(guards.values()):
            why = "MAFNet met the AP rule but failed a guard; " + why.split("; ", 1)[1]
    return {"selected_model": selected, "profiles_frozen": ["primary", "tier1_sensitivity"], "reason": why, **steps}
