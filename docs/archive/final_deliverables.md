# Final Deliverables

This document maps the course assignment to the repository. The cohort,
features, preprocessing, model suite and corrected benchmark all run from one
command:

```bash
python -m pipeline run --profile full --run-dir results/<run>
```
The table maps the original course assignment to its implementation and reports. Later experiments use the [corrected six-hour cohort](../cohort_admission_reason.md).

## Assignment Mapping

| Assignment item | Repository evidence |
|---|---|
| Course task 1: cohort selection and flow chart | `src/cohort_selection.py`, `report/REPORT.md` |
| Course task 2: feature extraction and descriptive analysis | `src/extract_features.py`, `docs/feature_dictionary.csv` |
| Course task 3: preprocessing strategies | `src/preprocessing/`, `docs/leakage_checklist.md`, `docs/evaluation_protocol.md` |
| Course task 4: model development and evaluation | `src/experiments/run_model_suite.py`, `src/experiments/run_corrected_benchmark.py`, `src/models/mafnet/` |
| Final sharing of code, results, descriptions, and conclusion | `report/REPORT.md`, `docs/results_summary.md`, `results/<run>/final_summary.md` |

## Final Summary

The pipeline's `report` stage writes `results/<run>/final_summary.md`. To
regenerate it by hand from a model-suite directory:

```bash
python src/experiments/generate_final_summary.py \
  --model-suite-dir results/<run>/model_suite \
  --output-path results/<run>/final_summary.md
```

The generated summary includes assignment traceability, model-suite status,
primary test metrics, threshold-policy results, feature provenance, safety notes,
and the final conclusion. The corrected benchmark report is
`results/<run>/corrected_benchmark/benchmark_report.md`.

## Privacy Boundary

The final summary and benchmark report read aggregate CSV/JSON outputs only.
They do not write patient-level predictions or expose restricted MIMIC-IV data.
