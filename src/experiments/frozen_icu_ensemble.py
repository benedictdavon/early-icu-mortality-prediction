"""Inference from the archived six-hour ensemble and its fitted preprocessing."""

import json

import joblib
import numpy as np
import pandas as pd


def align_stays(values, stay_ids):
    """Align exact stay coverage and reject duplicates and invalid probabilities."""
    order = pd.Index(stay_ids, name="stay_id")
    if (order.hasnans or values.index.hasnans or not order.is_unique or not values.index.is_unique
            or not values.index.sort_values().equals(order.sort_values())):
        raise ValueError("Prediction stays must match evaluation stays exactly")
    result = values.reindex(order)
    if result.isna().any() or not result.between(0, 1).all():
        raise ValueError("Expected finite probabilities in [0, 1]")
    return result


class FrozenEnsemble:
    """Resolve the selection chain. Cache files are only used to check historical parity."""

    def __init__(self, bedside, trajectory, benchmark, config):
        self.config = config
        self.hashes = {}
        latest = self._record("trajectory_selection", trajectory / "selection.json")
        prior = self._record("bedside_selection", bedside / "selection.json", latest["previous_sha256"])
        self._record("trajectory_inputs", trajectory / "inputs.json", latest["inputs_sha256"])
        self._record("bedside_features", bedside / "features.json", prior["features_sha256"])
        ref = prior["reference"]
        reference = self._record("benchmark_selection", benchmark / "selection.json",
                                 ref["benchmark_selection_sha256"])
        self.manifest_sha256 = prior["manifest_sha256"]
        if self.manifest_sha256 != reference["manifest_sha256"]:
            raise ValueError("Bedside and MAFNet training cohorts differ")
        self.candidate = next(c for c in reference["candidates"] if c["name"] == ref["run"])
        if self.candidate["checkpoint"]["sha256"] != ref["checkpoint_sha256"]:
            raise ValueError("MAFNet checkpoint differs from the bedside selection")
        run = benchmark / "runs" / ref["run"]
        self.paths = {key: run / self.candidate[key]["path"] for key in ("checkpoint", "calibrator")}
        self.paths.update({key: run / f"{key}.joblib" for key in ("temporal_normalizer", "branch_preprocessor")})
        for key, path in self.paths.items():
            expected = self.candidate[key]["sha256"] if key in ("checkpoint", "calibrator") else None
            self._check(key, path, expected)
        self._check("mafnet_config", config)
        self.latest_weights = latest["weights"]
        self.prior_weights = prior["recipes"][prior["selected"]]
        if (set(self.latest_weights) != {"previous", "chart_lgb", "chart_xgb", "chart_resnet"}
                or set(self.prior_weights) != {"full_lgb", "full_xgb", "full_resnet", "mafnet"}):
            raise ValueError("Unexpected archived ensemble recipe")
        for weights in (self.latest_weights, self.prior_weights):
            if not np.isclose(sum(weights.values()), 1) or min(weights.values()) <= 0:
                raise ValueError("Invalid archived ensemble weights")
        self.tabular = {}
        for directory, record, components in (
            (bedside, prior, self.prior_weights.keys() - {"mafnet"}),
            (trajectory, latest, self.latest_weights.keys() - {"previous"}),
        ):
            for name in sorted(components):
                path = directory / f"{name}.joblib"
                self._check(name, path, record["artifacts"][name])
                self.tabular[name] = path
        self.selected = latest["selected"]
        self.validation = latest["validation"][self.selected]

    def _check(self, name, path, expected=None):
        from evaluation.selection import file_sha256

        digest = file_sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Archived {name} changed")
        self.hashes[name] = digest

    def _record(self, name, path, expected=None):
        self._check(name, path, expected)
        return json.loads(path.read_text(encoding="utf-8"))

    def mafnet(self, cohort, events, features, device):
        from experiments.run_corrected_benchmark import variant_config
        from training import train_mafnet as train

        if not features.stay_id.is_unique or set(features.stay_id) != set(cohort.stay_id):
            raise ValueError("Static and temporal stays differ")
        candidate = self.candidate
        config = variant_config(train.load_mafnet_config(self.config), candidate["model"], candidate["seed"])
        normalizer = joblib.load(self.paths["temporal_normalizer"])
        preprocessor = joblib.load(self.paths["branch_preprocessor"])
        calibrator = joblib.load(self.paths["calibrator"])
        checkpoint = train._torch_load_compatible(self.paths["checkpoint"], map_location=device)
        if checkpoint["config"] != config or calibrator.to_metadata() != candidate["calibration"]:
            raise ValueError("Saved MAFNet configuration or calibrator differs from selection")
        for branch in ("static", "aggregate"):
            key = f"{branch}_feature_names"
            if checkpoint[key] != getattr(preprocessor, f"{key}_"):
                raise ValueError(f"Fitted {branch} features differ from the checkpoint")

        bundle = train.build_mafnet_temporal_bundle(events, cohort, config=config, config_path=self.config)
        aligned = features.set_index("stay_id").loc[bundle["stay_ids"]].reset_index()
        if config["model"].get("use_aggregate_branch", True):
            branches = preprocessor.transform(aligned)
        else:
            # A T+S checkpoint does not consume aggregate features. A new extract
            # may omit summary columns for channels that never occurred there.
            static = train._branch_array(
                preprocessor.static_preprocessor_, aligned,
                preprocessor.static_columns_, preprocessor.static_feature_names_,
            )
            branches = {
                "x_static": static,
                "x_aggregate": np.zeros((len(aligned), len(checkpoint["aggregate_feature_names"])),
                                        dtype=np.float32),
            }
        # Dataset API requires a target array. These placeholders never enter the model.
        dataset = train.TemporalFusionDataset(
            normalizer.transform_bundle(bundle), y=np.zeros(len(aligned)), **branches,
        )
        model = train._build_mafnet_model(config, dataset[0], device=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        loader = train._loader(dataset, batch_size=config["training"]["batch_size"],
                               shuffle=False, seed=candidate["seed"])
        _, logits = train.predict_logits(model, loader, device=device)
        scores = pd.Series(calibrator.predict_proba(logits), index=pd.Index(bundle["stay_ids"], name="stay_id"))
        return align_stays(scores, cohort.stay_id)

    def predict(self, frame, mafnet):
        return self.predict_branches(frame, mafnet)[1]

    def predict_branches(self, frame, mafnet):
        """Return the frozen bedside prediction and the complete archived hybrid."""
        from experiments.run_bedside_benchmark import encoded, mean_probabilities

        parts = {"mafnet": align_stays(mafnet, frame.index)}
        for name, path in self.tabular.items():
            fitted = joblib.load(path)
            cols = fitted["columns"]
            # A named chart channel may have no observations in an entire new extract.
            x = encoded(frame.reindex(columns=cols), cols, fitted["categories"])
            parts[name] = pd.Series(mean_probabilities(fitted["models"], x), index=frame.index)
        parts["previous"] = sum(w * parts[name] for name, w in self.prior_weights.items())
        scores = sum(w * parts[name] for name, w in self.latest_weights.items())
        return align_stays(parts["previous"], frame.index), align_stays(scores, frame.index)
