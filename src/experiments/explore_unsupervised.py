"""Visualizations for Experiment 9: PICS + NALR Unsupervised Adaptation.

Figures generated:
  1. self_training_progression.pdf/png — Test accuracy vs round (mean ± std across runs)
  2. pseudo_label_accuracy.pdf/png     — Pseudo-label quality improving across rounds
  3. vs_supervised_baseline.pdf/png    — Compare rounds against k=1/k=5 supervised probes

Run after run_unsupervised.py:
    python src/experiments/explore_unsupervised.py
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


def _load_latest(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("unsupervised_*.json"))
    if not files:
        raise FileNotFoundError(f"No unsupervised results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def plot_self_training_progression(results: dict, output_path: Path) -> None:
    """Test accuracy and F1 vs self-training round, with CI bands."""
    agg = results.get("aggregated_per_round", [])
    zs = results.get("zero_shot_baseline", {})
    if not agg:
        print("  No aggregated_per_round data.")
        return

    rounds = [r["round"] for r in agg]
    acc_means = [r["test_accuracy_mean"] for r in agg]
    acc_stds = [r["test_accuracy_std"] for r in agg]
    f1_means = [r["test_f1_mean"] for r in agg]
    zs_acc = zs.get("accuracy")
    zs_f1 = zs.get("f1_macro")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0] + rounds, [zs_acc] + acc_means if zs_acc else acc_means,
            "o-", color="#4878CF", linewidth=2, markersize=7, label="Accuracy")
    if zs_acc is not None:
        all_means = [zs_acc] + acc_means
        all_stds = [0] + acc_stds
    else:
        all_means = acc_means
        all_stds = acc_stds
    x_all = [0] + rounds if zs_acc else rounds
    ax.fill_between(x_all,
                    [m - s for m, s in zip(all_means, all_stds)],
                    [m + s for m, s in zip(all_means, all_stds)],
                    alpha=0.15, color="#4878CF")

    f1_x = [0] + rounds if zs_f1 else rounds
    f1_all = ([zs_f1] + f1_means) if zs_f1 else f1_means
    ax.plot(f1_x, f1_all, "s--", color="#E8762B", linewidth=1.5, markersize=6,
            label="Macro-F1")

    if zs_acc:
        ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
        ax.text(0.05, zs_acc + 0.005, "Zero-shot init", fontsize=7, color="gray")

    ax.set_xlabel("Self-Training Round")
    ax.set_ylabel("Score")
    ax.set_xticks([0] + rounds if zs_acc else rounds)
    ax.set_xticklabels(
        ["ZS\n(init)"] + [f"Round {r}" for r in rounds] if zs_acc
        else [f"Round {r}" for r in rounds]
    )
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("PICS + NALR Self-Training Progression")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_pseudo_label_accuracy(results: dict, output_path: Path) -> None:
    """Pseudo-label quality (training set accuracy) across rounds."""
    agg = results.get("aggregated_per_round", [])
    if not agg:
        return

    rounds = [r["round"] for r in agg]
    pl_accs = [r["pseudo_label_acc_mean"] for r in agg]

    # Also collect per-run round data for std bands
    per_run = results.get("per_run_rounds", [])
    if per_run:
        per_round_vals = {r: [] for r in rounds}
        for run in per_run:
            for rd in run:
                if rd["round"] in per_round_vals:
                    per_round_vals[rd["round"]].append(rd["pseudo_label_acc"])
        stds = [np.std(per_round_vals[r]) for r in rounds]
    else:
        stds = [0.0] * len(rounds)

    init_pl = results.get("initial_pseudo_label_accuracy")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    x_vals = [0] + rounds if init_pl else rounds
    y_vals = ([init_pl] + pl_accs) if init_pl else pl_accs
    y_stds = [0.0] + stds if init_pl else stds

    ax.plot(x_vals, y_vals, "o-", color="#6ACC65", linewidth=2, markersize=7,
            label="Pseudo-label accuracy")
    ax.fill_between(x_vals,
                    [y - s for y, s in zip(y_vals, y_stds)],
                    [y + s for y, s in zip(y_vals, y_stds)],
                    alpha=0.15, color="#6ACC65")

    if init_pl:
        ax.axvline(0, color="gray", linestyle=":", alpha=0.5)

    ax.set_xlabel("Self-Training Round")
    ax.set_ylabel("Pseudo-label Accuracy (train set)")
    ax.set_xticks(x_vals)
    ax.set_xticklabels(
        ["ZS init"] + [f"R{r}" for r in rounds] if init_pl else [f"R{r}" for r in rounds]
    )
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("Pseudo-Label Accuracy Across Rounds")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_vs_supervised_baseline(results: dict, output_path: Path,
                                 supervised_e2_path: Path | None = None) -> None:
    """Compare unsupervised rounds against supervised k=1 and k=5 probes."""
    agg = results.get("aggregated_per_round", [])
    zs = results.get("zero_shot_baseline", {})
    if not agg:
        return

    # Load supervised baselines from E2 if available
    sup_baselines: dict[str, float] = {}
    if supervised_e2_path and supervised_e2_path.exists():
        with open(supervised_e2_path) as f:
            e2 = json.load(f)
        for k in [1, 5]:
            ks = str(k)
            if "biomedclip_probe" in e2 and ks in e2["biomedclip_probe"]:
                agg_e2 = e2["biomedclip_probe"][ks].get("aggregated", {})
                if "accuracy" in agg_e2:
                    sup_baselines[f"BiomedCLIP probe k={k}"] = agg_e2["accuracy"]["mean"]

    rounds = [r["round"] for r in agg]
    acc_means = [r["test_accuracy_mean"] for r in agg]
    zs_acc = zs.get("accuracy")

    fig, ax = plt.subplots(figsize=(6.5, 4))

    # Unsupervised progression
    x_all = [0] + rounds if zs_acc else rounds
    y_all = ([zs_acc] + acc_means) if zs_acc else acc_means
    ax.plot(x_all, y_all, "o-", color="#4878CF", linewidth=2, markersize=7,
            label="PICS+NALR (unsupervised)")

    # Supervised reference lines
    ref_colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    for i, (label, val) in enumerate(sup_baselines.items()):
        ax.axhline(val, color=ref_colors[i % len(ref_colors)], linestyle="--",
                   linewidth=1.2, label=f"{label} ({val:.3f})")

    if zs_acc:
        ax.text(0.05, zs_acc + 0.005, "Zero-shot", fontsize=7, color="gray")

    ax.set_xlabel("Self-Training Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_xticks(x_all)
    ax.set_xticklabels(
        ["ZS"] + [f"R{r}" for r in rounds] if zs_acc else [f"R{r}" for r in rounds]
    )
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Unsupervised (PICS+NALR) vs Supervised Baselines")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_9"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    try:
        results = _load_latest(results_dir)
    except FileNotFoundError as e:
        print(e)
        return

    # Try to find E2 results for supervised comparison
    e2_files = sorted((PROJECT_ROOT / "results" / "experiment_2").glob("few_shot_*.json"))
    e2_path = e2_files[-1] if e2_files else None

    for fmt in ("pdf", "png"):
        plot_self_training_progression(results, figures_dir / f"self_training_progression.{fmt}")
        plot_pseudo_label_accuracy(results, figures_dir / f"pseudo_label_accuracy.{fmt}")
        plot_vs_supervised_baseline(results, figures_dir / f"vs_supervised_baseline.{fmt}",
                                     supervised_e2_path=e2_path)

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
