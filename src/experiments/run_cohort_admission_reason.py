"""Run controlled six-hour cohort and ICU admission-reason comparisons."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd

from admission_reason import (
    AUDIT_ITEMS, DIAGNOSIS_ITEMS, aggregate_audit, classify, local_sample_audit, read_chart_items, structured_reasons,
)
from cohort_expansion import (
    KEYS, build_eligible, reserve_new_patients, split_counts, unseen_patients, verify_shared_identities,
)
from frozen_icu_ensemble import FrozenEnsemble
from matched_icu_models import CONTRASTS, FAMILIES, SEEDS, compare, fit_condition, score_condition


METRICS = ("average_precision", "auc_roc")


def use_benchmark_sources(corrected, trajectory):
    """Use the corrected pipeline plus the three namespaces extended by the follow-up."""
    sys.path.insert(0, str(corrected.resolve() / "src"))
    for package in ("experiments", "feature_extraction", "models.tabular"):
        module = importlib.import_module(package)
        module.__path__.append(str(trajectory.resolve() / "src" / package.replace(".", "/")))
    # The historical scripts prepend their own source directory for direct execution.
    # Import them once, then keep all shared modules resolved from the corrected checkout.
    original = sys.path[:]
    try:
        importlib.import_module("experiments.run_corrected_benchmark")
        importlib.import_module("experiments.run_bedside_benchmark")
        importlib.import_module("experiments.run_trajectory_benchmark")
    finally:
        sys.path[:] = original


def write_json(path, payload):
    # Publish complete documents without replacing another process's result.
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def open_archive(args):
    return FrozenEnsemble(args.bedside_dir, args.trajectory_dir, args.benchmark_dir, args.mafnet_config)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical_manifest(raw):
    from data.split_manifest import load_split_manifest

    return load_split_manifest(raw / "processed/split_manifest.csv")


def inventory(args):
    from data.split_manifest import apply_split_manifest
    from evaluation.selection import file_sha256

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "cohort_inventory.json").exists() or (out / "new_patients.csv").exists():
        raise ValueError("Use a separate output directory for a new cohort reservation")
    raw = args.new_data_dir or args.data_dir
    if args.new_data_dir and not args.identity_evidence:
        raise ValueError("Supply verified shared patient, admission and stay namespace provenance")
    manifest, metadata = historical_manifest(args.data_dir)
    original = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=KEYS)
    apply_split_manifest(original, manifest)
    history_paths = [args.data_dir / "processed_pre_repair/final_cohort.csv", *args.historical_cohort]
    if not all(path.is_file() for path in history_paths):
        raise ValueError("Supply the original pre-repair cohort and earlier partition/cohort exports")
    histories = [original, *(pd.read_csv(path, usecols=KEYS) for path in history_paths)]
    eligible, raw_stays, flow = build_eligible(raw)
    for history in histories:
        verify_shared_identities(raw_stays, history)
    new, duplicates = unseen_patients(eligible, histories)
    if not args.new_data_dir:
        apply_split_manifest(eligible, manifest)
    reserved = reserve_new_patients(new, args.holdout_fraction)
    manifest_path = out / "new_patients.csv"
    digest = None
    if len(reserved):
        with manifest_path.open("x", encoding="utf-8", newline="") as file:
            reserved[[*KEYS, "intime", "split", "mortality"]].to_csv(file, index=False)
        digest = file_sha256(manifest_path)
    report = {
        "flow": flow,
        "eligible": split_counts(eligible),
        "raw_icu_patients": int(raw_stays.subject_id.nunique()),
        "eligible_historical_duplicates": duplicates,
        "eligible_genuinely_new": len(new),
        "historical_splits": metadata["splits"],
        "historical_manifest_sha256": metadata["manifest_sha256"],
        "historical_export_sha256": [file_sha256(path) for path in history_paths],
        "identity_evidence": args.identity_evidence or "same course extract; shared subject/admission/stay keys",
        "extract_sha256": extract_hashes(raw),
        "overlap": [
            {"history_patients": int(history.subject_id.nunique()),
             "shared_eligible_patients": int(eligible.subject_id.isin(history.subject_id).sum()),
             "shared_icu_patients": int(raw_stays.loc[raw_stays.subject_id.isin(history.subject_id),
                                                    "subject_id"].nunique()),
             "shared_stays": int(eligible.stay_id.isin(history.stay_id).sum())}
            for history in histories
        ],
        "reservation_seed": 173,
        "holdout_fraction": args.holdout_fraction,
        "new_manifest_sha256": digest,
        "new_splits": {name: split_counts(reserved.loc[reserved.split.eq(name)]) for name in ("expansion", "fresh")},
    }
    write_json(out / "cohort_inventory.json", report)
    print(json.dumps(report, indent=2), flush=True)


def audit_reasons(args):
    from data.split_manifest import apply_split_manifest

    manifest, meta = historical_manifest(args.data_dir)
    processed = args.data_dir / "processed"
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=[*KEYS, "intime"])
    apply_split_manifest(cohort, manifest)
    cohort = cohort.merge(manifest[["stay_id", "split"]], on="stay_id", validate="one_to_one")
    cohort = cohort.loc[cohort.split.isin(["train", "validation"])]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"manifest_sha256": meta["manifest_sha256"], **audit_source(args.data_dir, cohort)}
    if args.new_data_dir:
        flow = read_json(args.output_dir / "cohort_inventory.json")
        reserved = read_reservation(args.output_dir, flow)
        if extract_hashes(args.new_data_dir) != flow["extract_sha256"]:
            raise ValueError("Expansion source differs from reserved extract")
        expansion = reserved.loc[reserved.split.eq("expansion")].reset_index()
        payload["expansion_manifest_sha256"] = flow["new_manifest_sha256"]
        payload["expansion"] = audit_source(args.new_data_dir, expansion)
    write_json(args.output_dir / "admission_source_audit.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def landmark_sensitivity(args):
    from cohort_expansion import landmark_cohort
    from feature_extraction.prediction_time import prediction_time

    manifest, meta = historical_manifest(args.data_dir)
    historical = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=[*KEYS, "intime", "earliest_record"],
                             parse_dates=["intime", "earliest_record"])
    historical = historical.merge(manifest, on=["subject_id", "stay_id"], validate="one_to_one", how="outer",
                                  indicator=True)
    if not historical._merge.eq("both").all():
        raise ValueError("Historical cohort differs from manifest")
    cohort = landmark_cohort(args.data_dir)
    verify_shared_identities(cohort, historical)
    added = cohort.loc[~cohort.stay_id.isin(historical.stay_id)]
    removed = historical.loc[~historical.stay_id.isin(cohort.stay_id)]
    if len(removed):
        raise ValueError("Removing the chart requirement unexpectedly excluded historical stays")
    late = historical.earliest_record.gt(prediction_time(historical.intime))
    report = {"historical_manifest_sha256": meta["manifest_sha256"], "historical_patients": len(historical),
              "landmark": split_counts(cohort), "added": split_counts(added), "removed": len(removed),
              "first_chart_after_cutoff": late.groupby(historical.split).sum().astype(int).to_dict()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "landmark_sensitivity.json", report)
    print(json.dumps(report, indent=2))


def audit_source(raw, cohort):
    charts = raw / "icu/_chartevents.csv"
    timed = classify(read_chart_items(charts, cohort.stay_id), cohort)
    dictionary = pd.read_csv(raw / "icu/_d_items.csv")
    item_names = dictionary.set_index("itemid").label
    report = aggregate_audit(timed, cohort)
    for item in AUDIT_ITEMS:
        report[str(item)]["dictionary_label"] = item_names.get(item)
    return {"sources": report, "local_sample": local_sample_audit(timed)}


def extract_hashes(raw):
    from evaluation.selection import file_sha256

    return {name: file_sha256(raw / name) for name in
            ("icu/_icustays.csv", "hosp/_admissions.csv", "label/_label_death.csv")}


def read_reservation(out, flow):
    from evaluation.selection import file_sha256

    path = out / "new_patients.csv"
    if not flow["new_manifest_sha256"] or file_sha256(path) != flow["new_manifest_sha256"]:
        raise ValueError("A verified nonempty new-patient reservation is required")
    reserved = pd.read_csv(path, parse_dates=["intime"]).set_index("stay_id", verify_integrity=True)
    if reserved.subject_id.duplicated().any() or set(reserved.split) != {"expansion", "fresh"}:
        raise ValueError("Invalid expansion and holdout assignment")
    return reserved


def verify_processed_rows(frame, expected, *, check_intime=False):
    cols = ["subject_id", "hadm_id", "intime"] if check_intime else ["subject_id", "hadm_id", "mortality"]
    indexed = frame.set_index("stay_id", verify_integrity=True)
    if not indexed[cols].reindex(expected.index).equals(expected[cols]):
        raise ValueError("Corrected processed inputs disagree with reserved stay, patient, time or label")
    return indexed.loc[expected.index]


def reason_block(raw, cohort, items):
    rows = read_chart_items(raw / "icu/_chartevents.csv", cohort.stay_id, items)
    return structured_reasons(classify(rows, cohort), cohort.stay_id, items)


def check_reason_audit(out, items, manifest_hash, expansion_hash=None):
    if not items:
        return
    audit = read_json(out / "admission_source_audit.json")
    if audit["manifest_sha256"] != manifest_hash or len(set(items)) != len(items):
        raise ValueError("Admission-reason audit or requested fields differ from the study plan")
    if expansion_hash and audit.get("expansion_manifest_sha256") != expansion_hash:
        raise ValueError("Audit the reserved expansion partition before using reason features")
    for item in items:
        source = audit["sources"][str(item)]
        covered = source["eligible_patients"]["train"]
        if expansion_hash:
            extra = audit["expansion"]["sources"][str(item)]
            if extra["dictionary_label"] != source["dictionary_label"]:
                raise ValueError("Admission reason has different meanings across extracts")
            covered += extra["eligible_patients"]["expansion"]
        if not covered:
            raise ValueError("No timely training records for the requested reason")


def prepare_new(args):
    from evaluation.selection import file_sha256
    from experiments.run_bedside_benchmark import read_base_events
    from feature_extraction.bedside_signals import (
        STATIC_COLUMNS, additional_signals, admission_context, exam_records, infusion_records,
    )
    from feature_extraction.observation_eligibility import observation_rule_metadata

    out = args.output_dir
    if (out / "new_features.json").exists() or (out / "matched_selection.json").exists():
        raise ValueError("New features have already been frozen for this run")
    flow = read_json(out / "cohort_inventory.json")
    check_reason_audit(out, args.reason_item, flow["historical_manifest_sha256"], flow["new_manifest_sha256"])
    reserved = read_reservation(out, flow)
    raw = args.new_data_dir
    if extract_hashes(raw) != flow["extract_sha256"]:
        raise ValueError("New raw inputs differ from the reserved extract")
    processed = raw / "processed"
    if read_json(processed / "observation_rules.json") != observation_rule_metadata():
        raise ValueError("Expected corrected six-hour observation metadata")
    source_cohort = pd.read_csv(processed / "final_cohort.csv", parse_dates=["intime"])
    cohort = verify_processed_rows(source_cohort, reserved, check_intime=True).reset_index()
    static = verify_processed_rows(
        pd.read_csv(processed / "extracted_features.csv", usecols=[*KEYS, "mortality", *STATIC_COLUMNS]), reserved,
    )[STATIC_COLUMNS]
    verify_processed_rows(pd.read_csv(processed / "extracted_features_expanded.csv",
                                      usecols=[*KEYS, "mortality"]), reserved)
    events = read_base_events(processed, source_cohort)
    matrix = reserved[["subject_id", "hadm_id", "mortality", "split"]].join([
        static, events, additional_signals(cohort, raw), infusion_records(cohort, raw), exam_records(cohort, raw),
        admission_context(cohort, raw), *trajectory_blocks(raw, cohort, args.reason_item),
    ])
    freeze = {"manifest_sha256": flow["new_manifest_sha256"], "reason_items": args.reason_item, "files": {}}
    if args.medication_orders:
        from medication_orders import DRUG_GROUPS, order_features

        pharmacy = raw / "hosp/_pharmacy.csv"
        matrix = matrix.join(order_features(pharmacy, cohort), validate="one_to_one")
        freeze["medication"] = {"drug_groups": DRUG_GROUPS, "pharmacy_sha256": file_sha256(pharmacy)}
    for split in ("expansion", "fresh"):
        path = out / f"{split}.parquet"
        matrix.loc[matrix.split.eq(split)].to_parquet(path)
        freeze["files"][path.name] = file_sha256(path)
    for name in ("first6h_events.csv", "extracted_features_expanded.csv", "final_cohort.csv"):
        freeze["files"][name] = file_sha256(processed / name)
    write_json(out / "new_features.json", freeze)


def trajectory_blocks(raw, cohort, reason_items):
    from feature_extraction.bedside_trajectories import (
        CHART_FIELDS, chart_indicators, extract_observations, make_trajectory_features, numeric_observations,
        sedation_starts,
    )
    from feature_extraction.observation_eligibility import classify_observation_events

    observations = numeric_observations(extract_observations(raw, cohort))
    course, _ = make_trajectory_features(pd.concat([observations, sedation_starts(raw, cohort)], ignore_index=True))
    chart = read_chart_items(raw / "icu/_chartevents.csv", cohort.stay_id, [*CHART_FIELDS, *reason_items])
    timed = classify_observation_events(chart.loc[chart.itemid.isin(CHART_FIELDS)],
                                       cohort, key_col="stay_id", source="chart")
    entries = timed.loc[timed.exclusion_reason.isna()].assign(
        field=lambda rows: rows.itemid.map(CHART_FIELDS),
        state=lambda rows: rows.value.astype("string").str.lower().str.strip(),
    )
    blocks = [course, chart_indicators(entries, cohort.stay_id)]
    if reason_items:
        reasons = classify(chart.loc[chart.itemid.isin(reason_items)], cohort)
        blocks.append(structured_reasons(reasons, cohort.stay_id, reason_items))
    return blocks


def prepared_partition(out, name, prepared, reserved):
    from evaluation.selection import file_sha256

    path = out / f"{name}.parquet"
    if file_sha256(path) != prepared["files"][path.name]:
        raise ValueError(f"Prepared {name} feature file changed")
    frame = pd.read_parquet(path)
    expected = reserved.loc[reserved.split.eq(name), ["subject_id", "hadm_id", "mortality", "split"]]
    if not frame.index.is_unique or not frame[expected.columns].sort_index().equals(expected.sort_index()):
        raise ValueError(f"Prepared {name} rows differ from frozen patient assignment")
    return frame


def verify_replay(out, archive):
    receipt = read_json(out / "incumbent_replay.json")
    if receipt["artifact_sha256"] != archive.hashes or set(receipt["replay"]) != {"validation", "test"}:
        raise ValueError("Archive differs from the verified historical replay")


def historical_branches(args, archive, valid):
    from evaluation.selection import file_sha256
    from experiments.run_bedside_benchmark import aligned_probabilities

    path = args.bedside_dir / "mafnet_validation.csv"
    if file_sha256(path) != read_json(args.bedside_dir / "selection.json")["reference"]["validation_sha256"]:
        raise ValueError("Archived validation predictions changed")
    reference = pd.Series(aligned_probabilities(path, valid), index=valid.index)
    return archive.predict_branches(valid, reference)


def medication_hybrid(args):
    import torch
    from evaluation.selection import file_sha256
    from experiments.run_trajectory_benchmark import inputs
    from medication_orders import DRUG_GROUPS, order_features
    from data.split_manifest import apply_split_manifest

    torch.set_num_threads(4)
    out = args.output_dir
    path = out / "medication_hybrid.json"
    if path.exists():
        raise ValueError("Medication hybrid already evaluated")
    screen = read_json(out / "medication_folds.json")
    archive = open_archive(args)
    matrix, sets = inputs(args.trajectory_dir, args.bedside_dir)
    manifest, meta = historical_manifest(args.data_dir)
    apply_split_manifest(matrix.reset_index(), manifest)
    pharmacy = args.data_dir / "hosp/_pharmacy.csv"
    if (meta["manifest_sha256"] != archive.manifest_sha256 or screen["manifest_sha256"] != archive.manifest_sha256
            or file_sha256(pharmacy) != screen["pharmacy_sha256"] or screen["drug_groups"] != DRUG_GROUPS):
        raise ValueError("Medication screening sources differ from validation sources")
    cohort = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=[*KEYS, "intime"])
    apply_split_manifest(cohort, manifest)
    development = matrix.loc[matrix.split.isin(["train", "validation"])]
    block = order_features(pharmacy, cohort.loc[cohort.stay_id.isin(development.index)])
    development = development.join(block, validate="one_to_one")
    train = development.loc[development.split.eq("train")]
    valid = development.loc[development.split.eq("validation")]
    previous, incumbent = historical_branches(args, archive, valid)
    predictions = {"incumbent": incumbent}
    hashes = {}
    for name, extra in (("baseline", []), ("medication", list(block))):
        fitted = fit_condition(train, valid, sets["assessments_chart"] + extra, [], args.device)
        artifact = out / f"medication_hybrid_{name}.joblib"
        joblib.dump(fitted, artifact)
        hashes[name] = file_sha256(artifact)
        predictions[name] = score_condition(fitted, valid, previous=previous, weights=archive.latest_weights)
    write_json(path, {"training": split_counts(train), "validation": split_counts(valid), "weights": archive.latest_weights,
                      "artifact_sha256": hashes, "screen_sha256": file_sha256(out / "medication_folds.json"),
                      "archive_sha256": archive.hashes, "seeds": SEEDS, "device": args.device,
                      **compare(valid, predictions, [("medication", "baseline"), ("medication", "incumbent")])})


def select_conditions(args):
    import torch
    from evaluation.selection import file_sha256
    from experiments.run_bedside_benchmark import metrics
    from experiments.run_trajectory_benchmark import inputs
    from sklearn.model_selection import train_test_split

    torch.set_num_threads(4)
    out = args.output_dir
    selection = out / "matched_selection.json"
    if selection.exists():
        raise ValueError("Selection is already frozen")
    flow = read_json(out / "cohort_inventory.json")
    check_reason_audit(out, args.reason_item, flow["historical_manifest_sha256"], flow["new_manifest_sha256"])
    archive = open_archive(args)
    verify_replay(out, archive)
    if flow["historical_manifest_sha256"] != archive.manifest_sha256:
        raise ValueError("The original training cohort differs from the archive")
    matrix, sets = inputs(args.trajectory_dir, args.bedside_dir)
    train = matrix.loc[matrix.split.eq("train")]
    valid = matrix.loc[matrix.split.eq("validation")]
    columns = sets["assessments_chart"]
    reason_columns = []
    if args.reason_item:
        development = pd.concat([train, valid])
        cohort = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=[*KEYS, "intime"])
        reasons = reason_block(args.data_dir, cohort.loc[cohort.stay_id.isin(development.index)], args.reason_item)
        train, valid = train.join(reasons), valid.join(reasons)
        reason_columns = list(reasons)

    stopping = valid
    validation_source = "historical_validation"
    prepared_hash = None
    expanded = None
    if flow["new_manifest_sha256"]:
        reserved = read_reservation(out, flow)
        historical = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=KEYS)
        new, duplicates = unseen_patients(reserved.reset_index(), [historical])
        if duplicates or len(new) != len(reserved):
            raise ValueError("A new patient overlaps the archived cohort")
        prepared = read_json(out / "new_features.json")
        if prepared["reason_items"] != args.reason_item or prepared["manifest_sha256"] != flow["new_manifest_sha256"]:
            raise ValueError("Prepared features differ from the planned comparison")
        prepared_hash = file_sha256(out / "new_features.json")
        extra = prepared_partition(out, "expansion", prepared, reserved)
        # An all-missing original validation block cannot measure the value of a
        # newly documented field. Hold out expansion patients before fitting.
        if (reason_columns and extra[reason_columns].notna().any().any()
                and not (valid[reason_columns].notna().any().any() and train[reason_columns].notna().any().any())):
            if not args.new_data_dir:
                raise ValueError("Supply --new-data-dir to score the expansion development partition")
            extra = extra.sort_index()
            counts = extra.mortality.value_counts()
            if len(counts) == 2 and counts.min() >= 2:
                fit, hold = train_test_split(extra, test_size=max(2, int(np.ceil(0.25 * len(extra)))),
                                             stratify=extra.mortality, random_state=173)
                if (hold.mortality.nunique() == 2 and fit[reason_columns].notna().any().any()
                        and hold[reason_columns].notna().any().any()):
                    extra, valid = fit, hold
                    validation_source = "expansion_development"
        expanded = pd.concat([train, extra], verify_integrity=True)
    conditions = {"A": (train, [])}
    if expanded is not None:
        conditions["B"] = (expanded, [])
    if reason_columns and valid[reason_columns].notna().any().any():
        if train[reason_columns].notna().any().any():
            conditions["C"] = (train, reason_columns)
        if expanded is not None and expanded[reason_columns].notna().any().any():
            conditions["D"] = (expanded, reason_columns)

    if validation_source == "expansion_development":
        previous, incumbent = new_branches(args, archive, valid, prepared)
    else:
        previous, incumbent = historical_branches(args, archive, valid)
    artifacts, predictions, fit_counts, coverage = {}, {}, {}, {}
    for name, (rows, block) in conditions.items():
        fitted = fit_condition(rows, stopping, columns, block, args.device)
        path = out / f"condition_{name}.joblib"
        joblib.dump(fitted, path)
        artifacts[name] = file_sha256(path)
        predictions[name] = score_condition(fitted, valid, previous=previous, weights=archive.latest_weights)
        fit_counts[name] = split_counts(rows)
        coverage[name] = int(rows[block].notna().any(axis=1).sum()) if block else None
        print(name, metrics(valid, predictions[name]), flush=True)

    predictions["incumbent"] = incumbent
    medication_receipt = None
    if args.medication_challenger_dir:
        if expanded is None or "medication" not in prepared:
            raise ValueError("Prepare a new-patient reservation with --medication-orders")
        med_dir = args.medication_challenger_dir
        receipt_path = med_dir / "medication_hybrid.json"
        receipt = read_json(receipt_path)
        screen_path = med_dir / "medication_folds.json"
        screen = read_json(screen_path)
        source_model = med_dir / "medication_hybrid_medication.joblib"
        if (receipt["archive_sha256"] != archive.hashes or receipt["weights"] != archive.latest_weights
                or receipt["screen_sha256"] != file_sha256(screen_path)
                or screen["manifest_sha256"] != archive.manifest_sha256
                or screen["drug_groups"] != prepared["medication"]["drug_groups"]
                or file_sha256(source_model) != receipt["artifact_sha256"]["medication"]):
            raise ValueError("Medication challenger differs from its frozen development run")
        scoring = valid
        if validation_source == "historical_validation":
            from medication_orders import DRUG_GROUPS, order_features

            pharmacy = args.data_dir / "hosp/_pharmacy.csv"
            if screen["pharmacy_sha256"] != file_sha256(pharmacy) or DRUG_GROUPS != screen["drug_groups"]:
                raise ValueError("Historical pharmacy source or drug groups changed")
            patients = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=[*KEYS, "intime"])
            scoring = valid.join(order_features(pharmacy, patients.loc[patients.stay_id.isin(valid.index)]),
                                 validate="one_to_one")
        fitted = joblib.load(source_model)
        predictions["M"] = score_condition(fitted, scoring, previous=previous, weights=archive.latest_weights)
        target = out / "condition_M.joblib"
        shutil.copyfile(source_model, target)
        artifacts["M"] = file_sha256(target)
        if artifacts["M"] != receipt["artifact_sha256"]["medication"]:
            raise ValueError("Medication artifact changed during freezing")
        fit_counts["M"] = receipt["training"]
        medication_receipt = file_sha256(receipt_path)
    challengers = [name for name in artifacts if name != "A"]
    scores = {name: metrics(valid, predictions[name]) for name in challengers}
    selected = max(challengers, key=lambda name: tuple(scores[name][metric] for metric in METRICS),
                   default=None)
    comparisons = [*CONTRASTS, ("A", "incumbent")]
    if selected:
        comparisons.append((selected, "incumbent"))
    report = compare(valid, predictions, comparisons)
    write_json(selection, {
        "recipe": {"weights": archive.latest_weights, "seeds": SEEDS, "selection_metrics": METRICS, "device": args.device},
        "validation_source": validation_source, "early_stopping_source": "historical_validation",
        "expansion_development_seed": 173 if validation_source == "expansion_development" else None,
        "selected_challenger": selected, "artifact_sha256": artifacts, "prepared_sha256": prepared_hash,
        "medication_challenger_sha256": medication_receipt,
        "inventory_sha256": file_sha256(out / "cohort_inventory.json"), "incumbent_sha256": archive.hashes,
        "reason_items": args.reason_item, "training": fit_counts, "training_reason_coverage": coverage,
        "validation": split_counts(valid), "validation_reason_coverage": (
            int(valid[reason_columns].notna().any(axis=1).sum()) if reason_columns else None
        ), **report,
    })
    print(json.dumps(report, indent=2), flush=True)


def evaluate_fresh(args):
    from filelock import FileLock

    # Process death releases the OS lock. A permanent receipt pins retries to
    # the original recipe, inputs, models and device.
    with FileLock(str(args.output_dir / ".fresh.lock"), timeout=0):
        return evaluate_fresh_locked(args)


def new_branches(args, archive, frame, prepared):
    from evaluation.selection import file_sha256

    processed = args.new_data_dir / "processed"
    selected = []
    for name in ("final_cohort.csv", "first6h_events.csv", "extracted_features_expanded.csv"):
        path = processed / name
        if file_sha256(path) != prepared["files"][name]:
            raise ValueError(f"Changed corrected {name}")
        rows = pd.read_csv(path, low_memory=False)
        selected.append(rows.loc[rows.stay_id.isin(frame.index)])
    return archive.predict_branches(frame, archive.mafnet(*selected, args.device))


def evaluate_fresh_locked(args):
    import torch
    from evaluation.selection import file_sha256

    torch.set_num_threads(4)
    out = args.output_dir
    marker = out / "fresh_evaluation_started.json"
    if (out / "fresh_metrics.json").exists():
        raise ValueError("This frozen holdout evaluation has already completed")
    path = out / "matched_selection.json"
    decision = read_json(path)
    archive = open_archive(args)
    verify_replay(out, archive)
    if archive.hashes != decision["incumbent_sha256"]:
        raise ValueError("The incumbent changed after challenger selection")
    if not decision["selected_challenger"] or not decision["prepared_sha256"]:
        raise ValueError("Fresh scoring requires a reserved holdout and validation-selected challenger")
    reports = {"new_features.json": decision["prepared_sha256"], "cohort_inventory.json": decision["inventory_sha256"]}
    for name, digest in reports.items():
        if file_sha256(out / name) != digest:
            raise ValueError(f"Changed frozen {name}")
    flow = read_json(out / "cohort_inventory.json")
    reserved = read_reservation(out, flow)
    prepared = read_json(out / "new_features.json")
    fresh = prepared_partition(out, "fresh", prepared, reserved)
    models = {}
    for name, digest in decision["artifact_sha256"].items():
        path_model = out / f"condition_{name}.joblib"
        if file_sha256(path_model) != digest:
            raise ValueError(f"Changed frozen condition {name}")
        models[name] = joblib.load(path_model)
    run = {"selection_sha256": file_sha256(path), "manifest_sha256": flow["new_manifest_sha256"], "device": args.device}
    if marker.exists():
        started = read_json(marker)
        started.setdefault("device", decision["recipe"]["device"])
        if started != run:
            raise ValueError("Holdout recovery requires the identical frozen run")
    else:
        write_json(marker, run)
    previous, incumbent = new_branches(args, archive, fresh, prepared)
    weights = decision["recipe"].get("weights")  # Older receipts used the three-family blend.
    predictions = {name: score_condition(model, fresh, previous=previous, weights=weights)
                   for name, model in models.items()}
    predictions["incumbent"] = incumbent
    selected = decision["selected_challenger"]
    report = compare(fresh, predictions, [*CONTRASTS, (selected, "incumbent")])
    result = {**run, "holdout": split_counts(fresh), "selected_challenger": selected, **report}
    write_json(out / "fresh_metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)


def development_folds(args):
    import torch
    from sklearn.model_selection import StratifiedKFold
    from experiments.run_trajectory_benchmark import inputs
    from evaluation.selection import file_sha256

    torch.set_num_threads(4)
    out = args.output_dir
    if not args.reason_item:
        raise ValueError("Development folds require an audited admission-reason item")
    flow = read_json(out / "cohort_inventory.json")
    if flow["new_manifest_sha256"]:
        raise ValueError("Use the frozen fresh-holdout workflow for this reservation")
    check_reason_audit(out, args.reason_item, flow["historical_manifest_sha256"])
    path = out / "development_folds.json"
    if path.exists():
        raise ValueError("Development fold results already exist")
    matrix, sets = inputs(args.trajectory_dir, args.bedside_dir)
    development = matrix.loc[matrix.split.isin(["train", "validation"])]
    cohort = pd.read_csv(args.data_dir / "processed/final_cohort.csv", usecols=[*KEYS, "intime"])
    reasons = reason_block(args.data_dir, cohort.loc[cohort.stay_id.isin(development.index)], args.reason_item)
    development = development.join(reasons)
    train = development.loc[development.split.eq("train")]
    valid = development.loc[development.split.eq("validation")]
    if not train[list(reasons)].notna().any().any():
        raise ValueError("Approved reason block has no coverage in original training patients")
    folds = StratifiedKFold(3, shuffle=True, random_state=173)
    fold_counts = []
    predictions = {name: pd.Series(index=train.index, dtype="float64") for name in ("A", "C")}
    for fit, hold in folds.split(train, train.mortality):
        rows, seen_only_for_scoring = train.iloc[fit], train.iloc[hold]
        fold_counts.append({"training": split_counts(rows), "evaluation": split_counts(seen_only_for_scoring)})
        for name, block in (("A", []), ("C", list(reasons))):
            model = fit_condition(rows, valid, sets["assessments_chart"], block, args.device)
            predictions[name].loc[seen_only_for_scoring.index] = score_condition(model, seen_only_for_scoring)
    report = compare(train, predictions, [("C", "A")])
    result = {
        "reason_items": args.reason_item, "fold_seed": 173, "training_seeds": SEEDS, "folds": fold_counts,
        "coverage": {split: int(rows[list(reasons)].notna().any(axis=1).sum())
                     for split, rows in development.groupby("split")},
        "evaluation": split_counts(train), "early_stopping_validation": split_counts(valid),
        "inventory_sha256": file_sha256(out / "cohort_inventory.json"), **report,
    }
    write_json(path, result)
    print(json.dumps(result, indent=2), flush=True)


def verify_incumbent(args):
    import torch
    from experiments.run_bedside_benchmark import aligned_probabilities, metrics
    from experiments.run_trajectory_benchmark import inputs
    from data.split_manifest import apply_split_manifest, load_split_manifest

    torch.set_num_threads(4)
    archive = open_archive(args)
    matrix, _ = inputs(args.trajectory_dir, args.bedside_dir)
    processed = args.data_dir / "processed"
    manifest, meta = load_split_manifest(processed / "split_manifest.csv")
    if meta["manifest_sha256"] != archive.manifest_sha256:
        raise ValueError("Historical cohort differs from the archive")
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=[*KEYS, "intime"])
    apply_split_manifest(cohort, manifest)
    apply_split_manifest(matrix.reset_index(), manifest)
    events = pd.read_csv(processed / "first6h_events.csv", low_memory=False)
    features = pd.read_csv(processed / "extracted_features_expanded.csv", low_memory=False)
    recorded_test = json.loads((args.trajectory_dir / "test_metrics.json").read_text(encoding="utf-8"))
    if recorded_test["selection_sha256"] != archive.hashes["trajectory_selection"]:
        raise ValueError("Historical metrics were produced by a different selection")

    scores = {}
    for split, expected, cache in (
        ("validation", archive.validation, args.bedside_dir / "mafnet_validation.csv"),
        ("test", recorded_test["test"], archive.paths["checkpoint"].parent / "test_stay_predictions.csv"),
    ):
        frame = matrix.loc[matrix.split.eq(split)]
        cohort_split = cohort.loc[cohort.stay_id.isin(frame.index)]
        if not frame.mortality.eq(features.set_index("stay_id").mortality.reindex(frame.index)).all():
            raise ValueError("Historical feature labels differ")
        mafnet = archive.mafnet(cohort_split, events.loc[events.stay_id.isin(frame.index)],
                                features.loc[features.stay_id.isin(frame.index)], args.device)
        cache_prob = aligned_probabilities(cache, frame)
        error = float(np.max(np.abs(mafnet.reindex(frame.index) - cache_prob)))
        observed = metrics(frame, archive.predict(frame, mafnet))
        if error > 1e-5 or any(abs(observed[key] - expected[key]) > 1e-5 for key in METRICS):
            raise ValueError(f"Historical {split} replay differs from the archived predictions or metrics")
        scores[split] = {"n": len(frame), **observed, "max_mafnet_probability_error": error}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"artifact_sha256": archive.hashes, "historical_manifest_sha256": archive.manifest_sha256,
              "device": args.device, "replay": scores}
    write_json(args.output_dir / "incumbent_replay.json", report)
    print(json.dumps(scores, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected-root", type=Path, required=True)
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("landmark-sensitivity").set_defaults(run=landmark_sensitivity)
    discover = stages.add_parser("inventory")
    discover.add_argument("--new-data-dir", type=Path)
    discover.add_argument("--identity-evidence")
    discover.add_argument("--historical-cohort", type=Path, action="append", default=[])
    discover.add_argument("--holdout-fraction", type=float, default=0.5)
    discover.set_defaults(run=inventory)
    audit = stages.add_parser("audit-admission-reason")
    audit.add_argument("--new-data-dir", type=Path)
    audit.set_defaults(run=audit_reasons)
    prepare = stages.add_parser("prepare-new")
    prepare.add_argument("--new-data-dir", type=Path, required=True)
    prepare.add_argument("--medication-orders", action="store_true")
    add_reason_args(prepare)
    prepare.set_defaults(run=prepare_new)
    replay = stages.add_parser("verify-incumbent")
    add_archive_args(replay)
    replay.set_defaults(run=verify_incumbent)
    select = stages.add_parser("select")
    select.add_argument("--new-data-dir", type=Path)
    select.add_argument("--medication-challenger-dir", type=Path)
    add_archive_args(select)
    add_reason_args(select)
    select.set_defaults(run=select_conditions)
    folds = stages.add_parser("development-folds")
    for option in ("bedside-dir", "trajectory-dir"):
        folds.add_argument(f"--{option}", type=Path, required=True)
    folds.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    add_reason_args(folds)
    folds.set_defaults(run=development_folds)
    from medication_orders import medication_folds
    meds = stages.add_parser("medication-folds")
    for option in ("bedside-dir", "trajectory-dir"):
        meds.add_argument(f"--{option}", type=Path, required=True)
    meds.set_defaults(run=medication_folds)
    med_hybrid = stages.add_parser("medication-hybrid")
    add_archive_args(med_hybrid)
    med_hybrid.set_defaults(run=medication_hybrid)
    evaluate = stages.add_parser("evaluate-fresh")
    add_archive_args(evaluate)
    evaluate.add_argument("--new-data-dir", type=Path, required=True)
    evaluate.set_defaults(run=evaluate_fresh)
    args = parser.parse_args()
    use_benchmark_sources(args.corrected_root, args.trajectory_root)
    args.run(args)


def add_archive_args(parser):
    for option in ("bedside-dir", "trajectory-dir", "benchmark-dir", "mafnet-config"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def add_reason_args(parser):
    parser.add_argument("--reason-item", type=int, action="append", choices=DIAGNOSIS_ITEMS, default=[],
                        help="structured admission-diagnosis item approved by the development source audit")


if __name__ == "__main__":
    main()
