"""Regression coverage for the controlled cohort and admission-reason study."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


def test_pharmacy_orders_are_as_of_cutoff_and_deduplicated_across_chunks(tmp_path):
    from medication_orders import order_features

    t = pd.Timestamp("2021-01-01")
    cohort = pd.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20], "stay_id": [11, 22], "intime": [t, t]})
    cols = ["subject_id", "hadm_id", "poe_id", "pharmacy_id", "medication", "entertime", "verifiedtime"]
    records = [(1, 10, "A", 1, "Vancomycin IV", 0, 6), (1, 10, "A", 2, "vancomycin", 1, 2),
               (1, 10, None, 3, "unmapped", 1, 2), (1, 10, "B", 4, "ketamine", 4, 7),
               (1, 10, "C", 5, "ketamine", 3, 2), (1, 10, "D", 6, "ketamine", -1, 1),
               (1, 20, "E", 7, "ketamine", 0, 1), (2, 20, "F", 8, "ketamine", 0, None)]
    rows = pd.DataFrame(records, columns=cols)
    for col in ["entertime", "verifiedtime"]:
        rows[col] = t + pd.to_timedelta(rows[col], unit="h")
    path = tmp_path / "pharmacy.csv"
    rows.to_csv(path, index=False)
    block = order_features(path, cohort, chunksize=1)
    assert block.verified_order_count.tolist() == [2, 0]
    assert block.order__antibacterials.tolist() == [1, 0]
    assert block.order__sedatives.sum() == 0


def test_landmark_eligibility_is_independent_of_chart_presence():
    from cohort_expansion import at_six_hour_landmark

    t = pd.Timestamp("2021-01-01 22:00")
    cutoff = t + pd.Timedelta(hours=6)
    rows = pd.DataFrame({"intime": [t] * 5, "outtime": [cutoff, cutoff, t, cutoff, pd.NaT],
                         "deathtime": [pd.NaT, cutoff, pd.NaT, t, pd.NaT],
                         "earliest_record": [pd.NaT, cutoff + pd.Timedelta(days=1), t, t, t]})
    assert at_six_hour_landmark(rows).tolist() == [True, True, False, False, False]


def test_expansion_only_reason_and_recoverable_fresh_evaluation(tmp_path, monkeypatch):
    """Run selection and final scoring with synthetic patients and small model doubles."""
    import run_cohort_admission_reason as runner
    from evaluation.selection import file_sha256
    from sklearn.metrics import average_precision_score, roc_auc_score

    reason = "admission_reason_226987"

    def frame(start, size, split):
        ids = list(range(start, start + size))
        return pd.DataFrame({"stay_id": ids, "subject_id": ids, "hadm_id": ids, "split": split,
                             "mortality": [i % 2 for i in ids], "intime": pd.Timestamp("2020-01-01"),
                             "feature": [i % 3 for i in ids]}).set_index("stay_id")

    original = pd.concat([frame(1, 10, "train"), frame(11, 6, "validation")])
    processed = tmp_path / "processed"
    processed.mkdir()
    original.reset_index().to_csv(processed / "final_cohort.csv", index=False)
    reserve = pd.concat([frame(20, 24, "expansion"), frame(60, 8, "fresh")])
    reserve.reset_index().to_csv(tmp_path / "new_patients.csv", index=False)
    digest = file_sha256(tmp_path / "new_patients.csv")
    runner.write_json(tmp_path / "cohort_inventory.json", {"new_manifest_sha256": digest,
                      "historical_manifest_sha256": "old"})
    src = {"dictionary_label": "admission diagnosis", "eligible_patients": {"train": 0}}
    new = {**src, "eligible_patients": {"expansion": 24}}
    runner.write_json(tmp_path / "admission_source_audit.json", {"sources": {"226987": src}, "manifest_sha256": "old",
                      "expansion_manifest_sha256": digest, "expansion": {"sources": {"226987": new}}})
    files = {}
    for name, rows in reserve.groupby("split"):
        path = tmp_path / f"{name}.parquet"
        rows.assign(**{reason: "documented", "verified_order_count": 2}).to_parquet(path)
        files[path.name] = file_sha256(path)
    runner.write_json(tmp_path / "new_features.json", {"files": files, "reason_items": [226987], "medication": {"drug_groups": {}},
                      "manifest_sha256": digest})
    archive = SimpleNamespace(hashes={"model": "frozen"}, manifest_sha256="old", latest_weights={
        "chart_lgb": .25, "chart_xgb": .25, "chart_resnet": .25, "previous": .25})
    runner.write_json(tmp_path / "incumbent_replay.json", {"artifact_sha256": archive.hashes,
                      "replay": {"validation": {}, "test": {}}})
    args = SimpleNamespace(output_dir=tmp_path, data_dir=tmp_path, new_data_dir=tmp_path,
                           reason_item=[226987], device="cpu", bedside_dir=tmp_path, trajectory_dir=tmp_path,
                           medication_challenger_dir=tmp_path)
    import joblib
    med_path = tmp_path / "medication_hybrid_medication.joblib"
    joblib.dump({"reason": False, "medication": True}, med_path)
    screen = tmp_path / "medication_folds.json"
    runner.write_json(screen, {"drug_groups": {}, "manifest_sha256": "old"})
    runner.write_json(tmp_path / "medication_hybrid.json", {"training": {"patients": 10}, "archive_sha256": archive.hashes,
                      "weights": archive.latest_weights, "screen_sha256": file_sha256(screen),
                      "artifact_sha256": {"medication": file_sha256(med_path)}})
    monkeypatch.setattr(runner, "open_archive", lambda args: archive)
    monkeypatch.setattr(runner, "reason_block", lambda raw, cohort, items:
                        pd.DataFrame({reason: pd.NA}, index=pd.Index(cohort.stay_id, name="stay_id")))
    def metrics(rows, p):
        return {"average_precision": average_precision_score(rows.mortality, p),
                "auc_roc": roc_auc_score(rows.mortality, p)}
    monkeypatch.setitem(sys.modules, "experiments.run_bedside_benchmark", SimpleNamespace(metrics=metrics))
    monkeypatch.setitem(sys.modules, "experiments.run_trajectory_benchmark", SimpleNamespace(
        inputs=lambda *a: (original, {"assessments_chart": ["feature"]})))
    fitted_ids = []
    evaluated = []
    def fit(rows, stopping, cols, block, device):
        fitted_ids.append(set(rows.index))
        assert set(stopping.index) == set(original.query("split == 'validation'").index)
        return {"reason": bool(block)}
    def branches(args, archive, rows, prepared):
        evaluated.append(set(rows.index))
        prob = pd.Series(0.4, index=rows.index)
        return prob, prob
    def score(model, rows, previous, weights):
        assert weights == archive.latest_weights and previous.index.equals(rows.index)
        if model.get("medication"):
            assert rows.verified_order_count.eq(2).all()
        return .2 + .5 * rows.mortality if model["reason"] else previous
    monkeypatch.setattr(runner, "fit_condition", fit)
    monkeypatch.setattr(runner, "score_condition", score)
    monkeypatch.setattr(runner, "new_branches", branches)
    monkeypatch.setattr(runner, "compare", lambda *a: {})
    runner.select_conditions(args)
    decision = runner.read_json(tmp_path / "matched_selection.json")
    assert set(decision["training"]) == {"A", "B", "D", "M"} and decision["selected_challenger"] == "D"
    assert decision["validation_source"] == "expansion_development" and len(evaluated[0]) == 6
    assert fitted_ids[1] == fitted_ids[2] and all(s.isdisjoint(evaluated[0]) for s in fitted_ids)
    assert not (set.union(*fitted_ids, *evaluated) & set(reserve.query("split == 'fresh'").index))
    def interrupted(*args):
        raise RuntimeError("simulated interruption")
    monkeypatch.setattr(runner, "new_branches", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        runner.evaluate_fresh(args)
    assert not (tmp_path / "fresh_metrics.json").exists()
    monkeypatch.setattr(runner, "new_branches", branches)
    args.device = "cuda"
    with pytest.raises(ValueError, match="identical"):
        runner.evaluate_fresh(args)
    args.device = "cpu"
    runner.evaluate_fresh(args)
    assert evaluated[-1] == set(reserve.query("split == 'fresh'").index)
    assert runner.read_json(tmp_path / "fresh_metrics.json")["selected_challenger"] == "D"
    with pytest.raises(ValueError, match="completed"):
        runner.evaluate_fresh(args)


@pytest.fixture(autouse=True)
def experiment_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src/experiments"))


def test_excludes_previously_seen_patients_regardless_of_stay_or_partition():
    from cohort_expansion import reserve_new_patients, unseen_patients

    eligible = pd.DataFrame({
        "subject_id": range(1, 12), "hadm_id": range(101, 112), "stay_id": range(201, 212),
        "mortality": [0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1],
    })
    historical = [
        eligible.iloc[[0]].assign(split="train"),
        eligible.iloc[[1]].assign(hadm_id=900, stay_id=901, split="validation"),
        eligible.iloc[[2]].assign(split="test"),
    ]
    new, duplicates = unseen_patients(eligible, historical)
    assert duplicates == 3
    assert set(new.subject_id) == set(range(4, 12))
    splits = reserve_new_patients(new)
    assert len(splits.loc[splits.split.eq("fresh")]) == 4
    assert not set(splits.loc[splits.split.eq("fresh"), "subject_id"]).intersection(
        splits.loc[splits.split.eq("expansion"), "subject_id"],
    )
    pd.testing.assert_frame_equal(splits, reserve_new_patients(new.iloc[::-1]))


def test_rejects_reused_stay_under_a_different_patient():
    from cohort_expansion import unseen_patients

    candidate = pd.DataFrame({"subject_id": [1], "hadm_id": [10], "stay_id": [100]})
    with pytest.raises(ValueError, match="contradictory identities"):
        unseen_patients(candidate, [candidate.assign(subject_id=2)])


def test_admission_reason_respects_storage_clock_and_revisions(monkeypatch):
    import feature_extraction
    from admission_reason import classify, structured_reasons

    root = Path(__file__).resolve().parents[1]
    configured = os.environ.get("ICU_CORRECTED_ROOT")
    choices = [Path(configured)] if configured else [root, *root.parent.glob("t3-*")]
    corrected = next((folder / "src/feature_extraction" for folder in choices
                      if (folder / "src/feature_extraction/observation_eligibility.py").is_file()
                      and (folder / "src/feature_extraction/prediction_time.py").is_file()), None)
    if corrected is None:
        pytest.skip("Set ICU_CORRECTED_ROOT to the corrected source checkout")
    monkeypatch.syspath_prepend(str(corrected.parent))
    monkeypatch.setattr(feature_extraction, "__path__", [str(corrected), *feature_extraction.__path__])

    start = pd.Timestamp("2025-01-01")
    cohort = pd.DataFrame({
        "subject_id": [1, 2, 3, 4, 5, 6, 7], "hadm_id": [11, 12, 13, 14, 15, 16, 17],
        "stay_id": [101, 102, 103, 104, 105, 106, 107], "intime": start,
    })
    rows = pd.DataFrame([
        (1, 11, 101, 1, 2, "initial"),
        (1, 11, 101, 1, 6, "available revision"),
        (1, 11, 101, 1, 7, "late revision"),
        (1, 11, 101, 3, 4, "different assessment"),
        (2, 12, 102, 1, 7, "late only"),
        (3, 13, 103, 1, None, "unknown storage"),
        (5, 15, 105, 1, 2, "conflict one"),
        (5, 15, 105, 1, 2, "conflict two"),
        (6, 90, 106, 1, 2, "different admission"),
        (7, 17, 107, -1, 1, "before ICU"),
    ], columns=["subject_id", "hadm_id", "stay_id", "charttime", "storetime", "value"])
    for column in ("charttime", "storetime"):
        rows[column] = start + pd.to_timedelta(rows[column], unit="h")
    rows["itemid"] = 226987
    timed = classify(rows, cohort)
    assert timed.exclusion_reason.value_counts().to_dict() == {
        "available_after_cutoff": 2, "missing_storetime": 1, "admission_mismatch": 1, "outside_window": 1,
    }
    reasons = structured_reasons(timed, cohort.stay_id, [226987]).iloc[:, 0]
    assert reasons.index.tolist() == cohort.stay_id.tolist()
    assert reasons.loc[101] == "available revision"
    assert reasons.drop(index=101).isna().all()


def test_keeps_missing_reasons_and_ignores_unseen_categories():
    from matched_icu_models import reason_features

    stays = pd.Index([103, 101, 102], name="stay_id")
    rows = pd.DataFrame({"reason": pd.array(["new", "known", None], dtype="string")}, index=stays)
    encoded = reason_features(rows, {"reason": ["known"]})
    assert encoded.index.equals(stays)
    assert encoded.to_numpy().tolist() == [[0, 0], [0, 1], [1, 0]]


def test_predictions_align_to_stays_and_fail_on_bad_keys_or_values():
    from frozen_icu_ensemble import align_stays

    probabilities = pd.Series([0.8, 0.1, 0.5], index=[103, 101, 102])
    assert align_stays(probabilities, [101, 102, 103]).tolist() == [0.1, 0.5, 0.8]
    for keys in ([101, 102, 104], [101, 102, 102], [101, 102]):
        with pytest.raises(ValueError, match="must match evaluation stays"):
            align_stays(probabilities, keys)
    for incomplete in (probabilities.replace(0.8, float("nan")),
                       probabilities.astype("Float64").mask(probabilities.eq(0.8))):
        with pytest.raises(ValueError, match="finite probabilities"):
            align_stays(incomplete, [101, 102, 103])
