"""Single entry point for the corrected ICU benchmark.

Run from the checkout root, the directory that contains this package:

    python -m pipeline run --profile demo --run-dir results/demo_run
    python -m pipeline run --profile full --run-dir results/overnight_gpu_001
    python -m pipeline list-stages --profile full

The stages run in a fixed order (cohort, features, events, storetime_report, split_manifest,
validate_inputs, train_suite, train_xgboost, train_benchmark, evaluate, report). Each stage calls
an existing script or tool in a subprocess, writes a JSON record to <run-dir>/stage_records/, and
is skipped on resume only when its outputs still validate. Profiles live in configs/pipeline/.
See pipeline/engine.py for the resume rules and pipeline/cli.py for the options.
"""
