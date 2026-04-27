"""Visualizations for Experiment 5: Grad-CAM Localization results.

Figures generated:
  1. iou_by_model.pdf/png         — Mean IoU + std bar chart per model
  2. per_class_iou.pdf/png        — Per-class IoU grouped bar chart
  3. correct_vs_incorrect.pdf/png — IoU split by correct / incorrect predictions
  4. localization_metrics.pdf/png — IoU, Dice, Pointing-Game side-by-side

Run after run_gradcam.py has produced results:
    python src/experiments/explore_gradcam.py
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
    "biomedclip": "#6ACC65",
    "resnet": "#D65F5F",
}
MODEL_LABELS = {
    "biomedclip": "BiomedCLIP\n(saliency)",
    "resnet": "ResNet-50\n(Grad-CAM)",
}
CLASS_COLORS = {
    "benign": "#2ca02c",
    "malignant": "#d62728",
    "normal": "#4878CF",
}


def _load_latest(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("gradcam_*.json"))
    if not files:
        raise FileNotFoundError(f"No gradcam results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def plot_iou_by_model(agg: dict, output_path: Path) -> None:
    """Bar chart of mean IoU ± std per model."""
    models = [m for m in ("biomedclip", "resnet") if m in agg]
    means = [agg[m]["mean_iou"] for m in models]
    stds = [agg[m]["std_iou"] for m in models]
    labels = [MODEL_LABELS[m] for m in models]
    colors = [MODEL_COLORS[m] for m in models]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(labels, means, color=colors, edgecolor="white", width=0.5,
                  yerr=stds, capsize=5, error_kw={"elinewidth": 1.5})
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean IoU (vs lesion mask)")
    ax.set_ylim(0, min(1.0, max(means) * 1.5 + 0.05))
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Localization IoU — Saliency vs Grad-CAM")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def compute_per_class_iou(per_seed: list) -> dict:
    """Average per-class IoU across seeds from per_seed results."""
    class_names = ["benign", "malignant", "normal"]
    result = {}
    for model in ("biomedclip", "resnet"):
        class_vals: dict[str, list] = {cn: [] for cn in class_names}
        for seed_data in per_seed:
            if model not in seed_data:
                continue
            pc = seed_data[model].get("per_class_iou", {})
            for cn in class_names:
                v = pc.get(cn)
                if v is not None:
                    class_vals[cn].append(v)
        result[model] = {
            cn: float(np.mean(vals)) if vals else None
            for cn, vals in class_vals.items()
        }
    return result


def plot_per_class_iou(per_class_iou: dict, output_path: Path) -> None:
    """Grouped bar chart: per-class IoU for each model."""
    models = [m for m in ("biomedclip", "resnet") if m in per_class_iou]
    class_names = [cn for cn in ("benign", "malignant", "normal")
                   if any(per_class_iou[m].get(cn) is not None for m in models)]

    x = np.arange(len(class_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, model in enumerate(models):
        vals = [per_class_iou[model].get(cn) or 0.0 for cn in class_names]
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=MODEL_LABELS[model],
                      color=MODEL_COLORS[model], edgecolor="white")
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in class_names])
    ax.set_ylabel("Mean IoU")
    max_val = max(
        (per_class_iou[m].get(cn) or 0.0)
        for m in models for cn in class_names
    )
    ax.set_ylim(0, max(max_val * 1.5, 0.05))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-Class Localization IoU")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_correct_vs_incorrect(agg: dict, output_path: Path) -> None:
    """IoU comparison: correct predictions vs misclassifications."""
    models = [m for m in ("biomedclip", "resnet") if m in agg]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.arange(len(models))
    width = 0.35

    correct_vals = [agg[m].get("correct_iou") or 0.0 for m in models]
    incorrect_vals = [agg[m].get("incorrect_iou") or 0.0 for m in models]

    bars1 = ax.bar(x - width / 2, correct_vals, width, label="Correct predictions",
                   color="#2ca02c", edgecolor="white")
    bars2 = ax.bar(x + width / 2, incorrect_vals, width, label="Incorrect predictions",
                   color="#d62728", edgecolor="white")

    for bar, v in zip(list(bars1) + list(bars2), correct_vals + incorrect_vals):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, max(correct_vals + incorrect_vals) * 1.4 + 0.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Localization IoU: Correct vs Incorrect Predictions")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_localization_metrics(agg: dict, output_path: Path) -> None:
    """Side-by-side bar chart: IoU, Dice, Pointing-Game accuracy."""
    models = [m for m in ("biomedclip", "resnet") if m in agg]
    metrics = [("mean_iou", "IoU"), ("mean_dice", "Dice"), ("pointing_game_acc", "Pointing\nGame")]

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), sharey=False)

    for ax_idx, (metric_key, metric_label) in enumerate(metrics):
        ax = axes[ax_idx]
        vals = [agg[m].get(metric_key, 0.0) for m in models]
        colors = [MODEL_COLORS[m] for m in models]
        labels = [MODEL_LABELS[m] for m in models]
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(metric_label)
        ax.set_ylim(0, min(1.0, max(vals) * 1.4 + 0.05))
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(metric_label)

    fig.suptitle("Localization Metrics: BiomedCLIP Saliency vs ResNet Grad-CAM", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_5"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    try:
        results = _load_latest(results_dir)
    except FileNotFoundError as e:
        print(e)
        return

    agg = results.get("aggregated", {})
    if not agg:
        print("No aggregated results found — run run_gradcam.py first.")
        return

    per_class_iou = compute_per_class_iou(results.get("per_seed", []))

    for fmt in ("pdf", "png"):
        plot_iou_by_model(agg, figures_dir / f"iou_by_model.{fmt}")
        plot_per_class_iou(per_class_iou, figures_dir / f"per_class_iou.{fmt}")
        plot_correct_vs_incorrect(agg, figures_dir / f"correct_vs_incorrect.{fmt}")
        plot_localization_metrics(agg, figures_dir / f"localization_metrics.{fmt}")

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
