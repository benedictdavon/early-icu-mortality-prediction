"""Draw the subgroup figures from the aggregate subgroup results only.

Reads `report/subgroup_results.json` written by
`src/experiments/run_subgroup_analysis.py report`. No row-level data is read.
Writes light and dark PNGs of two figures:

- `subgroup_forest`: AUROC, observed-to-expected mortality and sensitivity at the
  validation-chosen threshold, per subgroup, for both final models.
- `subgroup_gain`: trajectory hybrid minus bedside ensemble (AP and AUROC) per subgroup.

    python tools/make_subgroup_figures.py --results report/subgroup_results.json --output-dir figures
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import THEMES, _style_axes  # noqa: E402

MODEL_ORDER = ["trajectory_hybrid", "bedside_ensemble"]


def _rows(results, model):
    return results["models"][model]["rows"]


def _layout(rows):
    """Y positions top to bottom with a gap and header before each variable."""
    positions, headers, y, previous = [], [], 0.0, None
    for row in rows:
        if row["variable"] != previous:
            if previous is not None:
                y += 0.6
            if row["variable"] != "Overall":
                headers.append((y, row["variable"]))
                y += 0.9
            previous = row["variable"]
        positions.append(y)
        y += 1.0
    return positions, headers, y


def _label(row):
    if not row["estimable"]:
        return f"{row['group']}  (n={row['n']:,}; too few deaths)"
    return f"{row['group']}  (n={row['n']:,}, {row['deaths']:,} deaths)"


def _legend(fig, theme, entries, y=0.005):
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=6) for _, c, m in entries]
    legend = fig.legend(handles, [label for label, _, _ in entries], loc="lower left",
                        bbox_to_anchor=(0.01, y), ncol=len(entries), frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(theme["text"])


def _forest_panel(ax, results, metric, positions, theme, *, reference=None, xlabel="", fmt="{:.2f}",
                  show_values=False):
    offsets = {"trajectory_hybrid": -0.17, "bedside_ensemble": 0.17}
    markers = {"trajectory_hybrid": "o", "bedside_ensemble": "s"}
    for model, color in zip(MODEL_ORDER, theme["series"]):
        for y, row in zip(positions, _rows(results, model)):
            value = row.get(metric)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                if model == MODEL_ORDER[0]:
                    ax.text(0.5, y, "not reported", transform=ax.get_yaxis_transform(), ha="center",
                            va="center", color=theme["muted"], fontsize=8)
                continue
            lo, hi = row.get(f"{metric}_ci", [value, value])
            yy = y + offsets[model]
            ax.plot([lo, hi], [yy, yy], color=color, linewidth=1.6, solid_capstyle="round")
            ax.plot([value], [yy], color=color, marker=markers[model], markersize=5.5,
                    markeredgecolor=theme["surface"], markeredgewidth=1.2, linestyle="none")
            if show_values and model == MODEL_ORDER[0]:
                ax.text(1.0, y, fmt.format(value), transform=ax.get_yaxis_transform(), ha="right",
                        va="center", color=theme["text2"], fontsize=7.5)
    if reference is not None:
        ax.axvline(reference, color=theme["muted"], linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    _style_axes(ax, theme)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def _y_axis(ax, rows, positions, headers, total, theme):
    ax.set_ylim(total - 0.3, -0.7)
    ax.set_yticks(positions)
    ax.set_yticklabels([_label(r) for r in rows], fontsize=8.5)
    for y, name in headers:
        ax.text(-0.02, y, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                color=theme["text"], fontsize=9.5, fontweight="bold")


def figure_forest(results, theme, path):
    rows = _rows(results, MODEL_ORDER[0])
    positions, headers, total = _layout(rows)
    overall = {m: _rows(results, m)[0] for m in MODEL_ORDER}
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.32 * total + 1.8), sharey=True,
                             facecolor=theme["surface"], gridspec_kw={"wspace": 0.08})
    panels = [
        ("auc_roc", "AUROC", overall["trajectory_hybrid"]["auc_roc"], "Discrimination (AUROC)"),
        ("observed_to_expected", "Observed / predicted deaths (1 = calibrated)", 1.0,
         "Calibration in the large"),
        ("sensitivity", "Share of deaths flagged", results["target_sensitivity"],
         "Sensitivity at the validation threshold"),
    ]
    for ax, (metric, xlabel, ref, title) in zip(axes, panels):
        _forest_panel(ax, results, metric, positions, theme, reference=ref, xlabel=xlabel)
        ax.set_title(title, color=theme["text"], fontsize=10.5, loc="left", pad=8)
    _y_axis(axes[0], rows, positions, headers, total, theme)
    fig.text(0.01, 0.995, f"Subgroup performance on the test set ({results['n_test']:,} patients)",
             color=theme["text"], fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.965, "Points are estimates, bars are 95% bootstrap intervals; dashed lines: "
             "overall trajectory-hybrid AUROC, perfect calibration, and the 80% sensitivity target",
             color=theme["text2"], fontsize=8.5, ha="left", va="top")
    _legend(fig, theme, [(results["models"][m]["label"], c, mk)
                         for m, c, mk in zip(MODEL_ORDER, theme["series"], ["o", "s"])])
    fig.subplots_adjust(left=0.24, right=0.99, top=1 - 1.05 / (0.32 * total + 1.8),
                        bottom=0.75 / (0.32 * total + 1.8) + 0.06)
    fig.savefig(path, dpi=160, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def figure_gain(results, theme, path):
    rows = _rows(results, "trajectory_hybrid")
    positions, headers, total = _layout(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.32 * total + 1.8), sharey=True,
                             facecolor=theme["surface"], gridspec_kw={"wspace": 0.08})
    color = theme["series"][0]
    for ax, metric, title in [
        (axes[0], "average_precision_vs_comparator", "Average precision"),
        (axes[1], "auc_roc_vs_comparator", "AUROC"),
    ]:
        for y, row in zip(positions, rows):
            value = row.get(metric)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                ax.text(0.5, y, "not reported", transform=ax.get_yaxis_transform(), ha="center",
                        va="center", color=theme["muted"], fontsize=8)
                continue
            lo, hi = row[f"{metric}_ci"]
            ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, solid_capstyle="round")
            ax.plot([value], [y], color=color, marker="o", markersize=5.5,
                    markeredgecolor=theme["surface"], markeredgewidth=1.2, linestyle="none")
        ax.axvline(0, color=theme["muted"], linewidth=1, zorder=0)
        _style_axes(ax, theme)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Trajectory hybrid minus bedside ensemble")
        ax.set_title(title, color=theme["text"], fontsize=10.5, loc="left", pad=8)
    _y_axis(axes[0], rows, positions, headers, total, theme)
    fig.text(0.01, 0.995, "Gain from the trajectory hybrid, by subgroup", color=theme["text"],
             fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.965, "Paired differences on the same test patients; bars are 95% bootstrap "
             "intervals", color=theme["text2"], fontsize=8.5, ha="left", va="top")
    fig.subplots_adjust(left=0.33, right=0.99, top=1 - 1.05 / (0.32 * total + 1.8), bottom=0.08)
    fig.savefig(path, dpi=160, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("report/subgroup_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        for name, draw in [("subgroup_forest", figure_forest), ("subgroup_gain", figure_gain)]:
            path = args.output_dir / f"{name}_{mode}.png"
            draw(results, theme, path)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
