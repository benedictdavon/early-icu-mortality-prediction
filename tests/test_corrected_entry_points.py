"""Acceptance test: the corrected README commands reach training on synthetic inputs.

Runs, through each entry point's `main()` with `sys.argv` set to the README
arguments: make_split_manifest -> validate_corrected_inputs -> run_model_suite
(logistic, train-only selection) -> train_mafnet (tiny dims, one epoch) ->
run_xgboost_ablation (cpu, tiny estimators) -> run_mafnet_ablations (two variants).
The features carry raw timestamp strings and NaNs, as the real extracted CSV does.
Asserts that every runner records the same manifest hash and that the suite and
MAFNet evaluate the same ordered test stay ids. CPU only, small synthetic data.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import build_first6h_events  # noqa: E402
import make_split_manifest  # noqa: E402
import run_xgboost_ablation  # noqa: E402
import validate_corrected_inputs  # noqa: E402
from cohort_selection import filter_eligible_stays  # noqa: E402
from experiments.run_mafnet_ablations import MAFNET_ABLATIONS, main as run_mafnet_ablations_main  # noqa: E402
from experiments.run_model_suite import main as run_model_suite_main  # noqa: E402
from training.train_mafnet import main as train_mafnet_main  # noqa: E402


N_SUBJECTS = 60
MAX_RUNTIME_SECONDS = 60.0


def _build_synthetic(tmp_path: Path) -> dict:
    rng = np.random.default_rng(7)
    rows = []
    stay_id = 1000
    for subject in range(N_SUBJECTS):
        for _ in range(1 + subject % 2):
            rows.append(
                {
                    "stay_id": stay_id,
                    "subject_id": 5000 + subject,
                    "hadm_id": 7000 + stay_id,
                    "mortality": int(rng.random() < 0.3),
                    "prior_metastatic_cancer": int(subject % 6 == 0),
                    "age": float(rng.normal(67, 12)),
                    "gender": "F" if stay_id % 2 == 0 else "M",
                    "gender_numeric": float(stay_id % 2 == 1),
                    "prev_dx_count_total": subject % 4,
                    "lactate_max": float(rng.gamma(2.0, 1.0)),
                    "map_min": float(rng.normal(72, 12)),
                }
            )
            stay_id += 1
    features = pd.DataFrame(rows)
    # The real extracted CSV carries raw timestamp strings and missing values.
    features["intime"] = "2026-01-01 00:00:00"
    features["admittime"] = "2025-12-31 20:00:00"
    features["window_end"] = "2026-01-01 06:00:00"
    features.loc[features.index % 7 == 0, "lactate_max"] = np.nan
    features.loc[features.index % 11 == 0, "map_min"] = np.nan

    cohort = pd.DataFrame(
        {
            "stay_id": features["stay_id"],
            "subject_id": features["subject_id"],
            "hadm_id": features["hadm_id"],
            "intime": "2026-01-01 00:00:00",
            "outtime": "2026-01-02 06:00:00",
        }
    )

    events = []
    # The last stay has no charted events. It stays in the cohort and the manifest.
    for idx, stay in enumerate(features["stay_id"].iloc[:-1]):
        for minutes, variable, value in [
            (5, "heart_rate", 70.0 + idx % 6),
            (10, "sbp", 110.0 - idx % 4),
            (60, "lactate", 1.0 + (idx % 5) * 0.5),
        ]:
            event_time = pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=minutes)
            events.append(
                {
                    "stay_id": stay,
                    "charttime": event_time,
                    "storetime": event_time,
                    "event_time": event_time,
                    "variable": variable,
                    "source": "chartevents",
                    "valuenum": value,
                }
            )
    events = pd.DataFrame(events, columns=build_first6h_events.EVENT_COLUMNS)

    data = tmp_path / "data"
    data.mkdir()
    paths = {
        "cohort": data / "final_cohort.csv",
        "baseline": data / "extracted_features.csv",
        "expanded": data / "extracted_features_expanded.csv",
        "events": data / "first6h_events.csv",
        "manifest": data / "split_manifest.csv",
        "run": tmp_path / "run",
        "config_dir": tmp_path / "model_configs",
        "mafnet_config": tmp_path / "mafnet_fast.yaml",
    }
    cohort.to_csv(paths["cohort"], index=False)
    features.to_csv(paths["baseline"], index=False)
    features.to_csv(paths["expanded"], index=False)
    events.to_csv(paths["events"], index=False)
    return paths


def _write_fast_configs(paths: dict) -> None:
    paths["config_dir"].mkdir()
    (paths["config_dir"] / "logistic.yaml").write_text(
        "model:\n  params:\n    C: 1.0\n    class_weight: balanced\n    max_iter: 500\n",
        encoding="utf-8",
    )
    config = yaml.safe_load((ROOT / "configs" / "mafnet.yaml").read_text(encoding="utf-8"))
    config["model"].update(
        {
            "temporal_hidden_dim": 16,
            "transformer_heads": 4,
            "transformer_ff_dim": 32,
            "static_hidden_dim": 8,
            "aggregate_hidden_dim_1": 16,
            "aggregate_hidden_dim_2": 8,
            "fusion_dim": 16,
            "classifier_hidden_1": 16,
            "classifier_hidden_2": 8,
        }
    )
    config["training"].update(
        {
            "batch_size": 8,
            "pretrain_epochs": 1,
            "max_epochs": 1,
            "early_stopping_patience": 1,
        }
    )
    paths["mafnet_config"].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _invoke(monkeypatch, entry, argv: list[str]):
    monkeypatch.setattr(sys, "argv", ["entry-point", *argv])
    return entry()


def _sha256_of_ids(ids) -> str:
    payload = ",".join(str(int(value)) for value in ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_corrected_commands_reach_training_with_one_manifest_and_test_set(tmp_path, monkeypatch, capsys):
    started = time.perf_counter()
    paths = _build_synthetic(tmp_path)
    _write_fast_configs(paths)
    run = paths["run"]
    manifest_csv = paths["manifest"]
    manifest_json = manifest_csv.with_suffix(".json")

    # 1. Shared manifest from the expanded extracted features.
    _invoke(
        monkeypatch,
        make_split_manifest.main,
        [
            "--features-path", str(paths["expanded"]),
            "--output-path", str(manifest_csv),
            "--cohort-version", "synthetic-entry-point-test",
            "--seed", "11",
        ],
    )
    assert manifest_csv.exists() and manifest_json.exists()
    manifest_sha = json.loads(manifest_json.read_text(encoding="utf-8"))["manifest_sha256"]

    # 2. Validation: hard gate, with the run dir recording the hash.
    exit_code = _invoke(
        monkeypatch,
        validate_corrected_inputs.main,
        [
            "--cohort", str(paths["cohort"]),
            "--features", str(paths["baseline"]),
            "--features", str(paths["expanded"]),
            "--events", str(paths["events"]),
            "--manifest", str(manifest_csv),
            "--run-dir", str(run),
            "--report", str(run / "corrected_input_validation.json"),
        ],
    )
    assert exit_code == 0, capsys.readouterr().err
    report = json.loads((run / "corrected_input_validation.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    record = json.loads((run / "split_manifest_record.json").read_text(encoding="utf-8"))
    assert record["manifest_sha256"] == manifest_sha

    # 3. Tabular suite on the ID-bearing extracted features, train-only selection.
    _invoke(
        monkeypatch,
        run_model_suite_main,
        [
            "--data-path", str(paths["expanded"]),
            "--split-manifest", str(manifest_csv),
            "--feature-selection", "logistic",
            "--max-features", "5",
            "--models", "logistic",
            "--config-dir", str(paths["config_dir"]),
            "--target-col", "mortality",
            "--seed", "42",
            "--bootstrap-iterations", "5",
            "--output-dir", str(run / "model_suite"),
        ],
    )
    suite_status = json.loads((run / "model_suite" / "model_suite_status.json").read_text(encoding="utf-8"))
    assert suite_status["split"]["source"] == "split_manifest"
    assert suite_status["split"]["manifest_sha256"] == manifest_sha
    assert suite_status["feature_selection"], "train-only feature selection was not recorded"
    completed = [row for row in suite_status["statuses"] if row["status"] == "completed"]
    assert completed, f"no model reached training: {suite_status['statuses']}"

    # 4. MAFNet with tiny dims and one epoch, on the same events, cohort, features and manifest.
    _invoke(
        monkeypatch,
        train_mafnet_main,
        [
            "--events-path", str(paths["events"]),
            "--cohort-path", str(paths["cohort"]),
            "--features-path", str(paths["expanded"]),
            "--split-manifest", str(manifest_csv),
            "--config", str(paths["mafnet_config"]),
            "--output-dir", str(run / "mafnet_full"),
            "--device", "cpu",
            "--pretrain-epochs", "1",
            "--max-epochs", "1",
            "--batch-size", "8",
            "--evaluate-test",
        ],
    )
    mafnet_summary = json.loads((run / "mafnet_full" / "run_summary.json").read_text(encoding="utf-8"))
    assert mafnet_summary["split"]["source"] == "split_manifest"
    assert mafnet_summary["split"]["manifest_sha256"] == manifest_sha
    assert (run / "mafnet_full" / "test_metrics.json").exists()

    # 5. XGBoost baseline vs expanded, same manifest and train-only selection (cpu, tiny).
    _invoke(
        monkeypatch,
        run_xgboost_ablation.main,
        [
            "--baseline-data-path", str(paths["baseline"]),
            "--expanded-data-path", str(paths["expanded"]),
            "--split-manifest", str(manifest_csv),
            "--feature-selection", "logistic",
            "--max-features", "5",
            "--device", "cpu",
            "--n-estimators", "5",
            "--early-stopping-rounds", "2",
            "--output-dir", str(run / "xgboost_expanded_ablation"),
        ],
    )
    xgb_summary_text = (run / "xgboost_expanded_ablation" / "ablation_summary.json").read_text(encoding="utf-8")
    assert xgb_summary_text.count(manifest_sha) >= 2, "both XGBoost ablation arms must record the manifest"

    # 6. MAFNet ablations (two variants to keep the test fast), same manifest.
    selected = ",".join(list(MAFNET_ABLATIONS)[:2])
    _invoke(
        monkeypatch,
        run_mafnet_ablations_main,
        [
            "--events-path", str(paths["events"]),
            "--cohort-path", str(paths["cohort"]),
            "--features-path", str(paths["expanded"]),
            "--split-manifest", str(manifest_csv),
            "--config", str(paths["mafnet_config"]),
            "--output-dir", str(run / "mafnet_ablations"),
            "--device", "cpu",
            "--ablations", selected,
            "--evaluate-test",
        ],
    )
    assert (run / "mafnet_ablations" / "mafnet_ablation_results.csv").exists()
    ablation_summary_files = list((run / "mafnet_ablations").glob("*.json"))
    assert ablation_summary_files, "MAFNet ablation runner wrote no JSON summary"
    assert any(manifest_sha in path.read_text(encoding="utf-8") for path in ablation_summary_files)

    # Same manifest, same ordered test stays, in the suite and in MAFNet.
    suite_ids = pd.read_csv(run / "model_suite" / "test_stay_ids.csv")["stay_id"].to_numpy()
    mafnet_ids = pd.read_csv(run / "mafnet_full" / "test_stay_ids.csv")["stay_id"].to_numpy()
    manifest = pd.read_csv(manifest_csv)
    expected_test = np.sort(manifest.loc[manifest["split"] == "test", "stay_id"].to_numpy())
    assert np.array_equal(suite_ids, expected_test)
    assert np.array_equal(mafnet_ids, expected_test)
    assert suite_status["test_stay_ids"]["sha256"] == mafnet_summary["test_stay_ids"]["sha256"]
    assert suite_status["test_stay_ids"]["sha256"] == _sha256_of_ids(expected_test)

    elapsed = time.perf_counter() - started
    print(f"corrected entry-point acceptance test ran in {elapsed:.1f}s")
    assert elapsed < MAX_RUNTIME_SECONDS


def test_cohort_built_by_real_eligibility_code_passes_the_cohort_gate(tmp_path, capsys):
    t0 = pd.Timestamp("2025-01-01 08:00:00")
    hour = pd.Timedelta(hours=1)
    first = pd.DataFrame(
        {
            "stay_id": [1, 2],
            "subject_id": [1, 2],
            "hadm_id": [101, 102],
            "intime": [t0, t0],
            "outtime": [t0 + 10 * hour, t0 + 10 * hour],
        }
    )
    earliest = pd.DataFrame({"stay_id": [1, 2], "earliest_record": [t0, t0]})
    admissions = pd.DataFrame({"hadm_id": [101, 102], "deathtime": [pd.NaT, pd.NaT]})
    cohort, _counts = filter_eligible_stays(first, earliest, admissions, None)
    path = tmp_path / "final_cohort.csv"
    cohort.to_csv(path, index=False)

    result = validate_corrected_inputs.validate_corrected_inputs(cohort_path=path)

    assert result["passed"] is True, result["failures"]
    assert {"stay_id", "subject_id", "hadm_id", "intime", "outtime"} <= set(pd.read_csv(path).columns)
    assert "duration_hours" not in pd.read_csv(path).columns


def test_validator_stops_the_chain_before_training_on_a_stale_cohort(tmp_path, monkeypatch, capsys):
    paths = _build_synthetic(tmp_path)
    _write_fast_configs(paths)
    cohort = pd.read_csv(paths["cohort"])
    cohort["duration_hours"] = 8.0
    cohort.to_csv(paths["cohort"], index=False)
    _invoke(
        monkeypatch,
        make_split_manifest.main,
        [
            "--features-path", str(paths["expanded"]),
            "--output-path", str(paths["manifest"]),
            "--cohort-version", "stale-cohort-test",
            "--seed", "11",
        ],
    )

    exit_code = _invoke(
        monkeypatch,
        validate_corrected_inputs.main,
        [
            "--cohort", str(paths["cohort"]),
            "--features", str(paths["expanded"]),
            "--events", str(paths["events"]),
            "--manifest", str(paths["manifest"]),
            "--run-dir", str(paths["run"]),
        ],
    )

    assert exit_code == 1
    assert "duration_hours" in capsys.readouterr().err
    assert not (paths["run"] / "model_suite").exists()
    assert not (paths["run"] / "mafnet_full").exists()
