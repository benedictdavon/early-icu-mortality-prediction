"""Draw the README result figures from aggregate outputs only.

Inputs are the aggregate `test_metrics.json` files written by the bedside and
trajectory `evaluate` steps (fixed-grid curves and equal-count calibration bins)
and the cohort stage's `cohort_flow.json` counts. No row-level data is read.

Those inputs can still imply counts of 1-9 patients: a bin size times its event
rate gives a death count, and a curve point gives missed deaths or false alarms.
Bins are merged and curve points thinned until none does, before anything is
drawn or written.

Writes light and dark PNGs of each figure, plus `figure_data.json` holding every
number that was plotted.

    python tools/make_figures.py \
        --bedside-metrics results/bedside/test_metrics.json \
        --trajectory-metrics results/trajectory/test_metrics.json \
        --cohort-flow data/processed/cohort_flow.json \
        --split-manifest-meta data/processed/split_manifest.json \
        --output-dir figures

To redraw from the published numbers alone, without any local results:

    python tools/make_figures.py --figure-data figures/figure_data.json --output-dir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-4 in fixed order, which
# clear the adjacent-pair colour-vision checks in both modes.
THEMES = {
    "light": {
        "surface": "#fcfcfb", "text": "#0b0b0b", "text2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
    },
    "dark": {
        "surface": "#1a1a19", "text": "#f0efec", "text2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500"],
    },
}

# Series in a fixed order so each model keeps its colour in every figure.
MODELS = [
    ("trajectory_hybrid", "Trajectory hybrid"),
    ("bedside_ensemble", "Bedside ensemble"),
    ("lightgbm_baseline", "LightGBM, original channels"),
    ("mafnet", "MAFNet-T+S"),
]


def load_series(bedside_path: Path, trajectory_path: Path) -> dict:
    bedside = json.loads(bedside_path.read_text(encoding="utf-8"))
    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    required = [(bedside, "curves"), (bedside, "calibration"), (trajectory, "curves"), (trajectory, "calibration")]
    for record, key in required:
        if key not in record:
            raise ValueError(
                f"metrics file lacks '{key}'; rerun the evaluate step with the current code"
            )
    comparisons = bedside["comparisons"]
    series = {
        "trajectory_hybrid": {"curves": trajectory["curves"]["selected"],
                              "calibration": trajectory["calibration"]["selected"]},
        "bedside_ensemble": {"curves": bedside["curves"], "calibration": bedside["calibration"]},
        "lightgbm_baseline": {"curves": comparisons["base_lgb"]["curves"],
                              "calibration": comparisons["base_lgb"]["calibration"]},
    }
    if "mafnet" in comparisons:
        series["mafnet"] = {"curves": comparisons["mafnet"]["curves"],
                            "calibration": comparisons["mafnet"]["calibration"]}
    return series


# Project rule: no published count may describe 1-9 patients, directly or by subtraction.
SMALL_CELL = 10


def merge_small_bins(bins: list[dict]) -> list[dict]:
    """Merge neighbouring calibration bins until each holds enough deaths and survivors.

    A bin's size and event rate are both published, so together they give its
    death count. A bin that fails is merged into its smaller neighbour.
    """
    cells = [{"n": int(b["n"]), "deaths": round(b["n"] * b["observed_event_rate"]),
              "risk": b["n"] * b["mean_predicted_probability"]} for b in bins]

    def ok(cell):
        return min(cell["deaths"], cell["n"] - cell["deaths"]) >= SMALL_CELL

    while len(cells) > 1:
        i = next((k for k, cell in enumerate(cells) if not ok(cell)), None)
        if i is None:
            break
        if i == 0:
            low = 0
        elif i == len(cells) - 1:
            low = i - 1
        else:
            low = i - 1 if cells[i - 1]["n"] <= cells[i + 1]["n"] else i
        a, b = cells[low:low + 2]
        cells[low:low + 2] = [{key: a[key] + b[key] for key in a}]
    if not all(ok(cell) for cell in cells):
        return []
    return [{"bin": index, "n": cell["n"], "mean_predicted_probability": cell["risk"] / cell["n"],
             "observed_event_rate": cell["deaths"] / cell["n"]} for index, cell in enumerate(cells)]


def thin_roc(roc: dict, deaths: int, survivors: int) -> dict:
    """Keep ROC points whose cells, and steps from the last kept point, are not 1-9."""
    kept = [(0.0, 0.0)]
    for fpr, tpr in zip(roc["fpr"], roc["tpr"]):
        caught, alarms = round(tpr * deaths), fpr * survivors
        steps = (caught - kept[-1][1] * deaths, alarms - kept[-1][0] * survivors)
        left = (deaths - caught, survivors - alarms)
        # Zero false alarms is a real point on the curve, not a small count.
        if steps[0] >= SMALL_CELL and (steps[1] >= SMALL_CELL or alarms == 0) and min(left) >= SMALL_CELL:
            kept.append((fpr, tpr))
    kept.append((1.0, 1.0))
    return {"fpr": [p[0] for p in kept], "tpr": [p[1] for p in kept]}


def thin_precision_recall(curve: dict, deaths: int, survivors: int, grid_step: float = 0.01) -> dict:
    """Keep precision-recall points whose cells, and steps between them, are not 1-9.

    Precision is interpolated, so the point behind a grid value may lie up to the
    end of its flat stretch, or one grid step past it. Only the end of a stretch
    is kept, and every bound allows for that extra step.
    """
    points = list(zip(curve["recall"], curve["precision"]))
    ends = [p for p, following in zip(points, points[1:] + [None]) if following is None or following[1] != p[1]]
    kept, last_caught, last_alarms = [], 0.0, 0.0
    for recall, precision in ends:
        if precision <= 0:
            continue
        odds = (1 - precision) / precision
        caught = recall * deaths
        most_caught = min(recall + grid_step, 1.0) * deaths
        if (caught - last_caught >= SMALL_CELL and caught * odds - last_alarms >= SMALL_CELL
                and (recall == 1.0 or deaths - most_caught >= SMALL_CELL)
                and survivors - most_caught * odds >= SMALL_CELL):
            kept.append((recall, precision))
            last_caught, last_alarms = most_caught, most_caught * odds
    return {"recall": [p[0] for p in kept], "precision": [p[1] for p in kept]}


def publishable_series(series: dict) -> dict:
    """The plotted series with no bin or curve point that implies a count of 1-9."""
    shown = {}
    for name, entry in series.items():
        curves, calibration = entry["curves"], entry["calibration"]
        deaths = round(curves["n"] * curves["prevalence"])
        survivors = curves["n"] - deaths
        shown[name] = {
            "curves": {**curves, "roc": thin_roc(curves["roc"], deaths, survivors),
                       "precision_recall": thin_precision_recall(curves["precision_recall"], deaths, survivors)},
            "calibration": {**calibration,
                            "reliability_curve": merge_small_bins(calibration["reliability_curve"])},
        }
    return shown


def _style_axes(ax, theme):
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["axis"])
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=theme["text2"], labelsize=9, length=0, pad=6)
    ax.grid(True, color=theme["grid"], linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(theme["text2"])
    ax.yaxis.label.set_color(theme["text2"])


def figure_roc_pr(series, theme, path):
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(10, 4.4), facecolor=theme["surface"])
    prevalence = None
    for (key, label), color in zip(MODELS, theme["series"]):
        if key not in series:
            continue
        curves = series[key]["curves"]
        prevalence = curves["prevalence"]
        roc_ax.plot(curves["roc"]["fpr"], curves["roc"]["tpr"], color=color, linewidth=2,
                    solid_capstyle="round", label=f"{label} (AUROC {curves['auc_roc']:.3f})")
        pr_ax.plot(curves["precision_recall"]["recall"], curves["precision_recall"]["precision"],
                   color=color, linewidth=2, solid_capstyle="round",
                   label=f"{label} (AP {curves['average_precision']:.3f})")
    roc_ax.plot([0, 1], [0, 1], color=theme["muted"], linewidth=1, label="Chance")
    pr_ax.axhline(prevalence, color=theme["muted"], linewidth=1,
                  label=f"Prevalence ({prevalence:.1%})")
    for ax, title, xlabel, ylabel in [
        (roc_ax, "ROC curve", "False positive rate", "True positive rate"),
        (pr_ax, "Precision-recall curve", "Recall (sensitivity)", "Precision"),
    ]:
        _style_axes(ax, theme)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, color=theme["text"], fontsize=11, loc="left", pad=10)
        legend = ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), frameon=False, fontsize=9,
                           handlelength=1.6, borderaxespad=0)
        for text in legend.get_texts():
            text.set_color(theme["text"])
    n = next(iter(series.values()))["curves"]["n"]
    fig.text(0.01, 0.985, f"Test-set discrimination, {n:,} patients", color=theme["text"],
             fontsize=12, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def figure_calibration(series, theme, path):
    fig, ax = plt.subplots(figsize=(5.6, 4.8), facecolor=theme["surface"])
    top = 0.0
    for (key, label), color in zip(MODELS, theme["series"]):
        if key not in series:
            continue
        cal = series[key]["calibration"]
        xs = [row["mean_predicted_probability"] for row in cal["reliability_curve"]]
        ys = [row["observed_event_rate"] for row in cal["reliability_curve"]]
        top = max(top, max(xs), max(ys))
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=theme["surface"], markeredgewidth=2, solid_capstyle="round",
                label=f"{label} (Brier {cal['brier_score']:.3f}, slope {cal['calibration_slope']:.2f})")
    limit = min(1.0, round(top + 0.05, 1))
    ax.plot([0, limit], [0, limit], color=theme["muted"], linewidth=1, label="Perfect calibration")
    _style_axes(ax, theme)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Mean predicted risk (risk-ordered bins, 10+ deaths and survivors each)")
    ax.set_ylabel("Observed mortality")
    ax.set_title("Calibration on the test set", color=theme["text"], fontsize=11, loc="left", pad=10)
    handles, labels = ax.get_legend_handles_labels()
    keys = [Line2D([], [], color=h.get_color(), linewidth=h.get_linewidth(),
                   marker=h.get_marker() if h.get_marker() not in (None, "None") else None,
                   markersize=6) for h in handles]
    legend = ax.legend(keys, labels, loc="upper left", bbox_to_anchor=(0, -0.17), frameon=False,
                       fontsize=9, numpoints=1, handlelength=1.6, borderaxespad=0)
    for text in legend.get_texts():
        text.set_color(theme["text"])
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


EXCLUSIONS = {
    "excluded_no_records": "no charted records",
    "excluded_left_icu_before_prediction": "left the ICU before hour {hours}",
    "excluded_died_before_prediction": "died before hour {hours}",
}


def pool_small_exclusions(flow: dict) -> list[dict]:
    """Exclusion counts, with any count of 1-9 merged into its neighbour.

    Hiding a small count is not enough: the cohort sizes before and after are
    published, so a single hidden step could be recovered by subtraction.
    """
    groups = [{"reasons": [key], "count": int(flow[key])} for key in EXCLUSIONS]
    while len(groups) > 1:
        small = next((i for i, g in enumerate(groups) if 0 < g["count"] < SMALL_CELL), None)
        if small is None:
            break
        first = min(small, len(groups) - 2)
        a, b = groups[first:first + 2]
        groups[first:first + 2] = [{"reasons": a["reasons"] + b["reasons"], "count": a["count"] + b["count"]}]
    return groups


def publishable_flow(flow: dict) -> dict:
    """Cohort flow with small exclusions merged and any other small count hidden."""
    rest = {key: value for key, value in flow.items() if key not in EXCLUSIONS}
    groups = [{**g, "count": suppress_small_counts({"count": g["count"]})["count"]}
              for g in pool_small_exclusions(flow)]
    return {**suppress_small_counts(rest), "exclusions": groups}


def suppress_small_counts(flow: dict) -> dict:
    """Replace counts between 1 and 9 with the string "<10"."""
    return {
        key: "<10" if (key != "prediction_hours" and isinstance(value, int) and 0 < value < SMALL_CELL)
        else value
        for key, value in flow.items()
    }


def _count(value) -> str:
    return "fewer than 10" if value == "<10" else f"{value:,}"


def flow_steps(flow: dict, split_counts: dict | None) -> list[tuple[str, str | None]]:
    hours = flow.get("prediction_hours", 6)
    steps = [
        (f"{flow['first_icu_stays'] + flow['excluded_repeat_icu_stays']:,} ICU stays"
         f" ({flow['patients_with_icu_stays']:,} patients)", None),
        (f"{flow['first_icu_stays']:,} first ICU stays",
         f"{flow['excluded_repeat_icu_stays']:,} repeat stays excluded"),
        (f"{flow['final_cohort']:,} eligible at hour {hours}",
         "\n".join(
             f"{_count(group['count'])} excluded: "
             + "\n  or ".join(EXCLUSIONS[reason].format(hours=hours) for reason in group["reasons"])
             for group in flow["exclusions"])),
    ]
    if split_counts:
        steps.append((
            f"Train {split_counts['train']:,} · validation {split_counts['validation']:,}"
            f" · test {split_counts['test']:,}",
            None,
        ))
    return steps


def figure_cohort_flow(flow, split_counts, theme, path):
    steps = flow_steps(flow, split_counts)
    fig, ax = plt.subplots(figsize=(7.6, 1.05 * len(steps) + 0.5), facecolor=theme["surface"])
    ax.set_facecolor(theme["surface"])
    ax.axis("off")
    height = len(steps) * 1.35
    ax.set_xlim(0.2, 9.4)
    ax.set_ylim(0.1, height - 0.1)
    accent = theme["series"][0]
    for index, (label, excluded) in enumerate(steps):
        y = height - index * 1.35 - 0.55
        box = FancyBboxPatch((0.4, y - 0.32), 4.6, 0.64, boxstyle="round,pad=0.02,rounding_size=0.08",
                             linewidth=1.5, edgecolor=accent, facecolor=theme["surface"])
        ax.add_patch(box)
        ax.text(2.7, y, label, ha="center", va="center", color=theme["text"], fontsize=10)
        if index < len(steps) - 1:
            ax.annotate("", xy=(2.7, y - 1.35 + 0.33), xytext=(2.7, y - 0.33),
                        arrowprops=dict(arrowstyle="-|>", color=theme["muted"], linewidth=1.2))
        if excluded:
            ax.annotate("", xy=(5.6, y + 0.67), xytext=(2.7, y + 0.67),
                        arrowprops=dict(arrowstyle="-|>", color=theme["muted"], linewidth=1.2))
            ax.text(5.75, y + 0.67, excluded, ha="left", va="center", color=theme["text2"], fontsize=9)
    ax.set_title("Cohort selection", color=theme["text"], fontsize=11, loc="left", pad=4)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=theme["surface"])
    plt.close(fig)


def split_counts_from_meta(path: Path | None) -> dict | None:
    if path is None:
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    splits = meta.get("splits")
    if not splits:
        return None
    return {name: int(splits[name]["n_rows"]) for name in ("train", "validation", "test")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bedside-metrics", type=Path)
    parser.add_argument("--trajectory-metrics", type=Path)
    parser.add_argument("--cohort-flow", type=Path)
    parser.add_argument("--split-manifest-meta", type=Path)
    parser.add_argument("--figure-data", type=Path,
                        help="redraw from a published figure_data.json instead of local results")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)

    local = (args.bedside_metrics, args.trajectory_metrics, args.cohort_flow)
    if args.figure_data:
        if any(local) or args.split_manifest_meta:
            parser.error("--figure-data replaces the metrics, cohort-flow and split-manifest inputs")
        published = json.loads(args.figure_data.read_text(encoding="utf-8"))
        series, flow, split_counts = (published[key] for key in ("series", "cohort_flow", "split_counts"))
    else:
        if not all(local):
            parser.error("give --bedside-metrics, --trajectory-metrics and --cohort-flow, or --figure-data")
        series = load_series(args.bedside_metrics, args.trajectory_metrics)
        flow = publishable_flow(json.loads(args.cohort_flow.read_text(encoding="utf-8")))
        split_counts = split_counts_from_meta(args.split_manifest_meta)
    series = publishable_series(series)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for mode, theme in THEMES.items():
        for name, draw in [
            ("roc_pr", lambda p, t=theme: figure_roc_pr(series, t, p)),
            ("calibration", lambda p, t=theme: figure_calibration(series, t, p)),
            ("cohort_flow", lambda p, t=theme: figure_cohort_flow(flow, split_counts, t, p)),
        ]:
            path = args.output_dir / f"{name}_{mode}.png"
            draw(path)
            written.append(path)
    data = {"series": series, "cohort_flow": flow, "split_counts": split_counts}
    (args.output_dir / "figure_data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
