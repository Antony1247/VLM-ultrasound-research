"""Visualizations for Experiment 8: Context-Aware Top-2 Refinement.

Figures generated:
  1. model_comparison.pdf/png     — Acc/F1/AUC bar chart: base vs context-aware vs linear probe
  2. per_seed_improvement.pdf/png — Per-seed accuracy delta (context-aware − base adapter)
  3. refinement_coverage.pdf/png  — Fraction of test images refined per seed (bar + mean line)

Run after run_context_aware.py:
    python src/experiments/explore_context_aware.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

MODEL_COLORS = {
    "linear_probe": "#6ACC65",
    "base_adapter": "#E8762B",
    "context_aware": "#4878CF",
}
MODEL_LABELS = {
    "linear_probe": "Linear Probe",
    "base_adapter": "DualAdapter\n(Stage 1)",
    "context_aware": "Context-Aware\n(Stage 2)",
}


def _load_latest(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("context_aware_*.json"))
    if not files:
        raise FileNotFoundError(f"No context_aware results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def plot_model_comparison(results: dict, output_path: Path) -> None:
    """Multi-metric bar chart comparing all three models."""
    agg = results.get("aggregated", {})
    if not agg:
        print("  No aggregated results.")
        return

    models = ["linear_probe", "base_adapter", "context_aware"]
    models = [m for m in models if m in agg]
    metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("auc_roc", "AUC-ROC")]

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    for ax_idx, (metric, ylabel) in enumerate(metrics):
        ax = axes[ax_idx]
        vals = [agg[m][metric]["mean"] for m in models if metric in agg[m]]
        ci_lo = [agg[m][metric]["ci_lower"] for m in models if metric in agg[m]]
        ci_hi = [agg[m][metric]["ci_upper"] for m in models if metric in agg[m]]
        errs = [(h - l) / 2 for l, h in zip(ci_lo, ci_hi)]
        colors = [MODEL_COLORS[m] for m in models if metric in agg[m]]
        labels = [MODEL_LABELS[m] for m in models if metric in agg[m]]

        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.5,
                      yerr=errs, capsize=4, error_kw={"elinewidth": 1.2})
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(errs) + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, min(1.0, max(vals) * 1.4 + 0.05))
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(ylabel)

    k = results.get("k", 20)
    fig.suptitle(f"Context-Aware Refinement (k={k}, 10 seeds)", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_per_seed_improvement(results: dict, output_path: Path) -> None:
    """Per-seed Δ accuracy: context-aware minus base adapter."""
    per_seed = results.get("per_seed", [])
    if not per_seed:
        print("  No per_seed data.")
        return

    seeds = [s["seed"] for s in per_seed]
    deltas = [
        s["context_aware"]["accuracy"] - s["base_adapter"]["accuracy"]
        for s in per_seed
        if "context_aware" in s and "base_adapter" in s
    ]
    if not deltas:
        return

    colors = ["#2ca02c" if d > 0 else "#d62728" for d in deltas]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(seeds, deltas, color=colors, edgecolor="white", width=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(np.mean(deltas), color="#4878CF", linestyle="--", linewidth=1.2,
               label=f"Mean Δ = {np.mean(deltas):+.3f}")
    for bar, v in zip(bars, deltas):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + (0.001 if v >= 0 else -0.003),
                f"{v:+.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Δ Accuracy (Context-Aware − Base Adapter)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-Seed Accuracy Improvement from Context-Aware Refinement")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_refinement_coverage(results: dict, output_path: Path) -> None:
    """Fraction of test images that were refined per seed."""
    per_seed = results.get("per_seed", [])
    if not per_seed:
        print("  No per_seed data.")
        return

    # Need total test count — infer from context or use a sensible default
    # n_refined / total_test (156 for BUSI default split)
    total_test = 156
    seeds = [s["seed"] for s in per_seed]
    n_refined = [s.get("n_refined", 0) for s in per_seed]
    fractions = [n / total_test for n in n_refined]
    mean_frac = np.mean(fractions)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(seeds, fractions, color="#4878CF", edgecolor="white", width=0.6, alpha=0.7)
    ax.axhline(mean_frac, color="#E8762B", linestyle="--", linewidth=1.5,
               label=f"Mean = {mean_frac:.1%}")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Fraction of Test Images Refined")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Fraction of Test Images Receiving Stage-2 Refinement")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_8"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    try:
        results = _load_latest(results_dir)
    except FileNotFoundError as e:
        print(e)
        return

    for fmt in ("pdf", "png"):
        plot_model_comparison(results, figures_dir / f"model_comparison.{fmt}")
        plot_per_seed_improvement(results, figures_dir / f"per_seed_improvement.{fmt}")
        plot_refinement_coverage(results, figures_dir / f"refinement_coverage.{fmt}")

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
