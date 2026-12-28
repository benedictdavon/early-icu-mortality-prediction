"""Replay a corrected MAFNet checkpoint for the optional bedside-model ensemble."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected-root", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    # The published branch and the corrected checkout have different MAFNet
    # implementations. Use the implementation that produced the checkpoint.
    sys.path.insert(0, str(args.corrected_root.resolve() / "src"))
    from data.split_manifest import load_split_manifest
    from evaluation.selection import file_sha256
    from experiments.run_corrected_benchmark import variant_config
    from training import train_mafnet as train

    source = args.processed_dir
    manifest, meta = load_split_manifest(source / "split_manifest.csv")
    selection = json.loads((args.benchmark_dir / "selection.json").read_text())
    if selection["manifest_sha256"] != meta["manifest_sha256"]:
        raise ValueError("MAFNet and bedside model split manifests differ")
    candidates = [c for c in selection["candidates"] if c["model"] == "MAFNet-T+S"]
    candidate = max(candidates, key=lambda c: (c["validation"]["average_precision"],
                                                c["validation"]["auc_roc"]))
    run = args.benchmark_dir / "runs" / candidate["name"]
    seed = candidate["seed"]
    config = variant_config(train.load_mafnet_config(args.config), candidate["model"], seed)
    for key in ["checkpoint", "calibrator"]:
        artifact = candidate[key]
        if file_sha256(run / artifact["path"]) != artifact["sha256"]:
            raise ValueError(f"Changed MAFNet {key}")
    bundle = train.build_mafnet_temporal_bundle(
        pd.read_csv(source / "first6h_events.csv"), pd.read_csv(source / "final_cohort.csv"),
        config=config, config_path=args.config,
    )
    data = train.prepare_mafnet_datasets(
        bundle, pd.read_csv(source / "extracted_features_expanded.csv"),
        split_manifest=manifest, seed=seed, evaluate_test=False, require_aggregate=False,
    )
    model = train._build_mafnet_model(config, data.datasets["train"][0], device=args.device)
    ckpt = train._torch_load_compatible(run / candidate["checkpoint"]["path"], map_location=args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    loader = train._loader(data.datasets["validation"], batch_size=config["training"]["batch_size"],
                           shuffle=False, seed=seed)
    labels, logits = train.predict_logits(model, loader, device=args.device)
    calibrator = joblib.load(run / candidate["calibrator"]["path"])
    probs = calibrator.predict_proba(logits)
    observed = [average_precision_score(labels, probs), roc_auc_score(labels, probs)]
    expected = [candidate["validation"][m] for m in ["average_precision", "auc_roc"]]
    if not np.allclose(observed, expected, atol=1e-5, rtol=0):
        raise ValueError(f"Replay does not reproduce the frozen validation metrics: {observed}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    idx = data.splits["validation"]
    out = args.output_dir / "mafnet_validation.csv"
    pd.DataFrame({"stay_id": data.stay_ids[idx], "label": labels, "probability": probs}).to_csv(
        out, index=False,
    )
    out.with_suffix(".json").write_text(json.dumps({
        "run": candidate["name"], "manifest_sha256": selection["manifest_sha256"],
        "checkpoint_sha256": candidate["checkpoint"]["sha256"], "validation_sha256": file_sha256(out),
        "benchmark_selection_sha256": file_sha256(args.benchmark_dir / "selection.json"),
    }, indent=2))
    print(f"Reproduced {candidate['name']} validation AP {observed[0]:.4f}, AUROC {observed[1]:.4f}")


if __name__ == "__main__":
    main()
