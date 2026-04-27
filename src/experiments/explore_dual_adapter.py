"""Visualizations for Experiment 7: Dual Adapter Tuning.

Figures generated:
  1. efficiency_curves.pdf/png   — Accuracy & F1 vs k: DualAdapter vs LinearProbe
  2. alpha_ablation.pdf/png      — Accuracy vs alpha at k=5
  3. adapter_vs_probe_gap.pdf/png — Δ accuracy (DualAdapter − LinearProbe) at each k

Run after run_dual_adapter.py:
    python src/experiments/explore_dual_adapter.py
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

MODEL_STYLES = {
    "dual_adapter": {
        "color": "#E8762B", "marker": "D", "linestyle": "-",
        "label": "DualAdapter (M + R)",
    },
    "linear_probe": {
        "color": "#6ACC65", "marker": "o", "linestyle": "--",
        "label": "Linear Probe (BiomedCLIP)",
    },
}


def _load_latest(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("dual_adapter_*.json"))
    if not files:
        raise FileNotFoundError(f"No dual_adapter results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def plot_efficiency_curves(results: dict, output_path: Path) -> None:
    """Side-by-side accuracy and F1 data efficiency curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax_idx, (metric, ylabel) in enumerate([("accuracy", "Accuracy"),
                                                ("f1_macro", "Macro-F1")]):
        ax = axes[ax_idx]
        for model_key, style in MODEL_STYLES.items():
            if model_key not in results:
                continue
            model_data = results[model_key]
            k_values = sorted(int(k) for k in model_data.keys())
            means, ci_lo, ci_hi = [], [], []
            for k in k_values:
                ks = str(k)
                agg = model_data[ks].get("aggregated", model_data[ks])
                if metric in agg:
                    means.append(agg[metric]["mean"])
                    ci_lo.append(agg[metric]["ci_lower"])
                    ci_hi.append(agg[metric]["ci_upper"])

            ax.plot(k_values, means,
                    marker=style["marker"], linestyle=style["linestyle"],
                    color=style["color"], label=style["label"],
                    linewidth=1.5, markersize=6)
            ax.fill_between(k_values, ci_lo, ci_hi, alpha=0.15, color=style["color"])

        ax.set_xlabel("Samples per class (k)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 50])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_title(ylabel)

    fig.suptitle("Dual Adapter vs Linear Probe — Data Efficiency (BUSI)", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_alpha_ablation(results: dict, output_path: Path) -> None:
    """Accuracy vs alpha at k=5."""
    abl = results.get("alpha_ablation", {})
    if not abl:
        print("  No alpha_ablation results found.")
        return

    alphas = sorted(float(a) for a in abl.keys())
    accs = [abl[str(a)]["accuracy"]["mean"] for a in alphas]
    f1s = [abl[str(a)]["f1_macro"]["mean"] for a in alphas]
    ci_lo = [abl[str(a)]["accuracy"]["ci_lower"] for a in alphas]
    ci_hi = [abl[str(a)]["accuracy"]["ci_upper"] for a in alphas]

    # Linear probe baseline at k=5
    lp_acc = None
    if "linear_probe" in results and "5" in results["linear_probe"]:
        lp_data = results["linear_probe"]["5"]
        agg = lp_data.get("aggregated", lp_data)
        lp_acc = agg.get("accuracy", {}).get("mean")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(alphas, accs, "o-", color="#E8762B", linewidth=2, markersize=7,
            label="DualAdapter accuracy")
    ax.fill_between(alphas, ci_lo, ci_hi, alpha=0.15, color="#E8762B")
    ax.plot(alphas, f1s, "s--", color="#4878CF", linewidth=1.5, markersize=6,
            label="DualAdapter F1")

    if lp_acc is not None:
        ax.axhline(lp_acc, color="#6ACC65", linestyle=":", linewidth=1.2,
                   label=f"Linear probe k=5 ({lp_acc:.3f})")

    ax.set_xlabel("Residual scale α")
    ax.set_ylabel("Score")
    ax.set_xscale("log")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_title("α Ablation — DualAdapter at k=5")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_adapter_vs_probe_gap(results: dict, output_path: Path) -> None:
    """Δ accuracy (DualAdapter − LinearProbe) at each k."""
    if "dual_adapter" not in results or "linear_probe" not in results:
        print("  Missing data for gap plot.")
        return

    da = results["dual_adapter"]
    lp = results["linear_probe"]
    k_values = sorted(set(int(k) for k in da) & set(int(k) for k in lp))
    if not k_values:
        return

    gaps = []
    for k in k_values:
        ks = str(k)
        da_agg = da[ks].get("aggregated", da[ks])
        lp_agg = lp[ks].get("aggregated", lp[ks])
        da_acc = da_agg["accuracy"]["mean"]
        lp_acc = lp_agg["accuracy"]["mean"]
        gaps.append(da_acc - lp_acc)

    colors = ["#2ca02c" if g > 0 else "#d62728" for g in gaps]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    bars = ax.bar([str(k) for k in k_values], gaps, color=colors, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    for bar, v in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + (0.002 if v >= 0 else -0.004),
                f"{v:+.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_xlabel("Samples per class (k)")
    ax.set_ylabel("Δ Accuracy (Adapter − Probe)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("DualAdapter Gain over Linear Probe")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_7"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    try:
        results = _load_latest(results_dir)
    except FileNotFoundError as e:
        print(e)
        return

    for fmt in ("pdf", "png"):
        plot_efficiency_curves(results, figures_dir / f"efficiency_curves.{fmt}")
        plot_alpha_ablation(results, figures_dir / f"alpha_ablation.{fmt}")
        plot_adapter_vs_probe_gap(results, figures_dir / f"adapter_vs_probe_gap.{fmt}")

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
