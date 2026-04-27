"""Generate visualizations for Experiment 3 (Fuzzy Clinical Decision Support) results."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Publication style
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

CATEGORY_COLORS = {
    "likely_benign": "#2ca02c",
    "probably_benign": "#98df8a",
    "indeterminate": "#ff7f0e",
    "suspicious": "#d62728",
    "highly_suspicious": "#8b0000",
}

CATEGORY_SHORT = {
    "likely_benign": "Likely\nbenign",
    "probably_benign": "Prob.\nbenign",
    "indeterminate": "Indet.",
    "suspicious": "Susp.",
    "highly_suspicious": "Highly\nsusp.",
}


def plot_category_distribution(results: dict, output_path: str | Path) -> None:
    """Stacked bar chart of fuzzy category distribution per ground truth class."""
    configs = ["full", "no_benign", "malignancy_only"]
    config_labels = ["Full (3 inputs)", "No benign (2 inputs)", "Malignancy only"]
    class_names = ["benign", "malignant", "normal"]
    categories = list(CATEGORY_COLORS.keys())

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    for ax_idx, (config, config_label) in enumerate(zip(configs, config_labels)):
        ax = axes[ax_idx]
        x = np.arange(len(class_names))
        width = 0.6
        bottom = np.zeros(len(class_names))

        for cat in categories:
            values = []
            for cls in class_names:
                total = results[config]["alignment"][cls]["total"]
                count = results[config]["alignment"][cls]["distribution"][cat]
                values.append(count / total if total > 0 else 0)
            values = np.array(values)

            ax.bar(x, values, width, bottom=bottom, label=CATEGORY_SHORT[cat],
                   color=CATEGORY_COLORS[cat], edgecolor="white", linewidth=0.5)
            bottom += values

        ax.set_xticks(x)
        ax.set_xticklabels([c.capitalize() for c in class_names])
        ax.set_title(config_label)
        ax.set_ylim(0, 1.05)
        if ax_idx == 0:
            ax.set_ylabel("Proportion")

    # Single legend below
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_safety_comparison(results: dict, output_path: str | Path) -> None:
    """Bar chart comparing safety metrics across ablation configs."""
    configs = ["full", "no_benign", "malignancy_only"]
    config_labels = ["Full\n(3 inputs)", "No benign\n(2 inputs)", "Malignancy\nonly"]

    flagged_pct = [results[c]["aggregated"]["flagged_pct"]["mean"] for c in configs]
    confident_pct = [results[c]["aggregated"]["confident_pct"]["mean"] for c in configs]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    bars1 = ax.bar(x - width / 2, flagged_pct, width, label="Misclassifications flagged",
                   color="#ff7f0e", edgecolor="white")
    bars2 = ax.bar(x + width / 2, confident_pct, width, label="Correct & confident",
                   color="#2ca02c", edgecolor="white")

    ax.set_ylabel("Proportion")
    ax.set_xticks(x)
    ax.set_xticklabels(config_labels)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_score_distributions(output_path: str | Path) -> None:
    """Histogram of suspicion scores by ground truth class (requires recomputation)."""
    from src.data.datasets import BUSIDataset
    from src.experiments.run_fuzzy import get_biomedclip_probs, load_config
    from src.fuzzy.inference import FuzzyClinicalDecision

    config = load_config()
    _, test_probs, test_labels = get_biomedclip_probs(config)

    fis = FuzzyClinicalDecision.from_data(test_probs, use_benign=True, use_entropy=True)
    scores, _ = fis.predict(test_probs)

    class_names = BUSIDataset.CLASS_NAMES
    colors = {"benign": "#2ca02c", "malignant": "#d62728", "normal": "#4878CF"}

    fig, ax = plt.subplots(figsize=(6, 4))

    for ci, cn in enumerate(class_names):
        mask = test_labels == ci
        ax.hist(scores[mask], bins=20, alpha=0.5, label=cn.capitalize(),
                color=colors[cn], edgecolor="white", range=(0, 1))

    # Mark category boundaries
    for boundary in [0.2, 0.4, 0.6, 0.8]:
        ax.axvline(boundary, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)

    ax.set_xlabel("Suspicion Score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Category labels at top
    cat_labels = ["Likely\nbenign", "Prob.\nbenign", "Indet.", "Susp.", "Highly\nsusp."]
    cat_centers = [0.1, 0.3, 0.5, 0.7, 0.9]
    for center, label in zip(cat_centers, cat_labels):
        ax.text(center, ax.get_ylim()[1] * 0.95, label, ha="center", va="top",
                fontsize=7, color="gray")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_3"
    result_files = sorted(results_dir.glob("fuzzy_*.json"))
    if not result_files:
        print("No results found.")
        return

    with open(result_files[-1]) as f:
        results = json.load(f)

    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    plot_category_distribution(results, figures_dir / "category_distribution.pdf")
    plot_category_distribution(results, figures_dir / "category_distribution.png")
    plot_safety_comparison(results, figures_dir / "safety_comparison.pdf")
    plot_safety_comparison(results, figures_dir / "safety_comparison.png")
    plot_score_distributions(figures_dir / "score_distributions.pdf")
    plot_score_distributions(figures_dir / "score_distributions.png")


if __name__ == "__main__":
    main()
