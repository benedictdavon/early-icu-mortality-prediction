"""Compare verified first-six-hour pharmacy orders on the original training folds."""

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


# Fixed before fitting. These indicators identify the listed drugs, not every
# member of a therapeutic class. Unmapped medications still count as orders.
DRUG_GROUPS = {
    "antibacterials": "vancomycin cefepime ceftriaxone cefazolin ceftazidime piperacillin meropenem ertapenem ampicillin ciprofloxacin levofloxacin metronidazole azithromycin doxycycline linezolid",
    "vasoactive": "norepinephrine epinephrine phenylephrine vasopressin dopamine dobutamine milrinone",
    "sedatives": "propofol dexmedetomidine midazolam lorazepam ketamine",
    "opioids": "fentanyl morphine hydromorphone oxycodone",
    "loop_diuretics": "furosemide bumetanide torsemide",
    "corticosteroids": "hydrocortisone methylprednisolone dexamethasone prednisone",
    "antiseizure": "levetiracetam phenytoin fosphenytoin valproate lacosamide phenobarbital",
    "antiarrhythmics": "amiodarone adenosine procainamide",
    "neuromuscular_blockers": "rocuronium vecuronium cisatracurium succinylcholine",
}


def order_features(path, cohort, chunksize=200_000):
    keys = ["subject_id", "hadm_id"]
    stays = cohort[[*keys, "stay_id", "intime"]].copy()
    if stays.duplicated(keys).any() or stays.stay_id.duplicated().any() or stays.isna().any().any():
        raise ValueError("Expected one identified index ICU stay per admission")
    stays["intime"] = pd.to_datetime(stays.intime)
    cols = [*keys, "poe_id", "pharmacy_id", "medication", "entertime", "verifiedtime"]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, dtype={"poe_id": "string", "pharmacy_id": "string"}):
        rows = chunk.merge(stays, on=keys, validate="many_to_one")
        entered = pd.to_datetime(rows.entertime, errors="coerce")
        verified = pd.to_datetime(rows.verifiedtime, errors="coerce")
        name = rows.medication.astype("string").str.strip().str.lower()
        keep = entered.ge(rows.intime) & verified.between(entered, rows.intime + pd.Timedelta(hours=6)) & name.ne("")
        rows = rows.loc[keep].copy()
        order = rows.poe_id.str.strip().replace("", pd.NA)
        rows["order"] = ("poe:" + order).fillna("pharmacy:" + rows.pharmacy_id)
        if rows.order.isna().any():
            raise ValueError("Verified order lacks both order and pharmacy identifiers")
        rows["drug"] = name.loc[rows.index]
        parts.append(rows[["stay_id", "order", "drug"]].drop_duplicates())
    orders = pd.concat(parts, ignore_index=True).drop_duplicates()
    index = pd.Index(stays.stay_id, name="stay_id")
    block = orders.groupby("stay_id").order.nunique().reindex(index, fill_value=0).to_frame("verified_order_count")
    for group, drugs in DRUG_GROUPS.items():
        pattern = r"\b(?:" + "|".join(map(re.escape, drugs.split())) + r")\b"
        matched = orders.drug.str.contains(pattern, na=False)
        block["order__" + group] = index.isin(orders.loc[matched, "stay_id"]).astype("uint8")
    return block


def medication_folds(args):
    from data.split_manifest import apply_split_manifest, load_split_manifest
    from evaluation.selection import file_sha256
    from experiments.run_bedside_benchmark import fit_family, mean_probabilities, metrics
    from experiments.run_trajectory_benchmark import inputs, design
    from matched_icu_models import compare
    from run_cohort_admission_reason import write_json

    output = args.output_dir / "medication_folds.json"
    if output.exists():
        raise ValueError("Medication results already exist")
    processed = args.data_dir / "processed"
    manifest, meta = load_split_manifest(processed / "split_manifest.csv")
    matrix, sets = inputs(args.trajectory_dir, args.bedside_dir)
    apply_split_manifest(matrix.reset_index(), manifest)
    train = matrix.loc[matrix.split.eq("train")]
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=["stay_id", "subject_id", "hadm_id", "intime"])
    apply_split_manifest(cohort, manifest)
    cohort = cohort.set_index("stay_id").loc[train.index]
    if not cohort.subject_id.equals(train.subject_id):
        raise ValueError("Pharmacy cohort patients do not match training rows")
    pharmacy = args.data_dir / "hosp/_pharmacy.csv"
    block = order_features(pharmacy, cohort.reset_index())
    train = train.join(block, validate="one_to_one")
    variants = {"baseline": [], "count": ["verified_order_count"], "classes": list(block)}
    predictions = {key: pd.Series(np.nan, index=train.index) for key in variants}
    fold_scores = []
    folds = StratifiedKFold(3, shuffle=True, random_state=173)
    for fold, (fit_ids, val_ids) in enumerate(folds.split(train, train.mortality), 1):
        fit, valid = train.iloc[fit_ids], train.iloc[val_ids]
        for key, extra in variants.items():
            x, xv, _, _ = design(fit, valid, sets["assessments_chart"] + extra)
            models = fit_family("lgb", x, fit.mortality, seeds=(1,))
            prob = mean_probabilities(models, xv)
            predictions[key].loc[valid.index] = prob
            fold_scores.append({"fold": fold, "variant": key, **metrics(valid, prob)})
            print(fold_scores[-1], flush=True)
    report = compare(train, predictions, [("count", "baseline"), ("classes", "count"), ("classes", "baseline")])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output, {**report, "folds": fold_scores, "patients": len(train), "deaths": int(train.mortality.sum()),
                        "coverage": block.gt(0).sum().astype(int).to_dict(), "drug_groups": DRUG_GROUPS,
                        "manifest_sha256": meta["manifest_sha256"], "pharmacy_sha256": file_sha256(pharmacy),
                        "fold_seed": 173, "model_seed": 1})
