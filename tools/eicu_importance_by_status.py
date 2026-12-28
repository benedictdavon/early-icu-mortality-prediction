"""Share of saved-model split gain by eICU crosswalk status (aggregate only).

    python tools/eicu_importance_by_status.py --bedside-dir results/bedside \
        --trajectory-dir results/trajectory --crosswalk docs/eicu_feasibility/crosswalk_coverage.csv

Reads the frozen LightGBM and XGBoost members of the trajectory hybrid, maps
each input column to its crosswalk family and sums normalized gain by status.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

VASO = {"epinephrine", "dobutamine", "dopamine", "phenylephrine", "norepinephrine", "milrinone", "vasopressin"}
RULES = [
    (r"^(added:)?pupil_(left|right)(_rank)?$", "pupil_reactivity"), (r"pupil_size", "pupil_size"),
    (r"(gag|cough)_reflex", "gag_cough_reflex"), (r"braden", "braden"), (r"motor_(ru|rl|lu|ll)", "motor_limb"),
    (r"strength_", "strength_limb"), (r"cap_refill", "cap_refill"), (r"cough_effort", "cough_effort"),
    (r"consciousness", "consciousness"), (r"follows_commands", "follows_commands"),
    (r"gcs_verbal_ett", "gcs_verbal_ett"), (r"_start$", None), (r"chart:(medical|cv)_history", "medical_cv_history"),
    (r"chart:breathing", "breathing_pattern_effort"), (r"chart:skin", "skin_temp_color"),
    (r"chart:(\w+)", r"\1"), (r"^added:(\w+)$", r"\1"),
]


def family(column):
    base = column.split("__")[0]
    if column.startswith(("chart__", "added__")):
        prefix, channel = column.split("__")[:2]
        base = f"{prefix}:{channel}"
    for pattern, target in RULES:
        m = re.search(pattern, base)
        if m:
            if target is None:
                drug = base.split(":")[-1].removesuffix("_start")
                return "vasoactive_start" if drug in VASO else "sedative_start"
            return m.expand(target)
    if base.endswith("_start_documented") or base in VASO:
        return "vasoactive_start"
    return base


def gains(path):
    fitted = joblib.load(path)
    total = None
    for m in fitted["models"]:
        s = (pd.Series(m.booster_.feature_importance("gain"), index=m.booster_.feature_name())
             if hasattr(m, "booster_") else pd.Series(m.get_booster().get_score(importance_type="total_gain")))
        s = s / s.sum()
        total = s if total is None else total.add(s, fill_value=0)
    total = total / total.sum()
    # one-hot columns are named <context>__<i>
    return total.groupby(lambda c: family(re.sub(r"__\d+$", "", c) if c.split("__")[0] in
                                          {"first_careunit", "admission_location", "admission_type"} else c)).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bedside-dir", type=Path, required=True)
    ap.add_argument("--trajectory-dir", type=Path, required=True)
    ap.add_argument("--crosswalk", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    cw = pd.read_csv(a.crosswalk)
    status = cw.loc[cw.denominator.eq("all_first_stays") & ~cw.family.str.contains(r"\["), ["family", "status"]]
    status = dict(zip(status.family, status.status))
    status.update({"timing": "n/a"})
    labs = set(cw.loc[cw.mimic_definition.str.startswith("labevents"), "family"])
    out = {}
    for name, path in {"full_lgb": a.bedside_dir / "full_lgb.joblib", "full_xgb": a.bedside_dir / "full_xgb.joblib",
                       "chart_lgb": a.trajectory_dir / "chart_lgb.joblib",
                       "chart_xgb": a.trajectory_dir / "chart_xgb.joblib"}.items():
        g = gains(path)
        unmapped = sorted(set(g.index) - set(status))
        by = g.groupby(lambda f: status.get(f, "unmapped")).sum().round(4).to_dict()
        split = g.groupby(lambda f: "lab (Tier 2 candidate)" if f in labs and status.get(f) == "ambiguous"
                          else status.get(f, "unmapped")).sum().round(4).to_dict()
        out[name] = {"share_by_status": by, "share_with_labs_separate": split, "unmapped_families": unmapped,
                     "top_families": {k: round(v, 4) for k, v in g.sort_values(ascending=False).head(12).items()}}
    text = json.dumps(out, indent=2)
    if a.output:
        a.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
