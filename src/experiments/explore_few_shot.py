"""Generate visualizations for Experiment 2 results."""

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

MODEL_STYLES = {
    "clip_probe": {"color": "#4878CF", "marker": "s", "linestyle": "--", "label": "CLIP (linear probe)"},
    "biomedclip_probe": {"color": "#6ACC65", "marker": "o", "linestyle": "-", "label": "BiomedCLIP (linear probe)"},
    "resnet_scratch": {"color": "#D65F5F", "marker": "^", "linestyle": ":", "label": "ResNet-50 (scratch)"},
    "resnet_pretrained": {"color": "#B47CC7", "marker": "D", "linestyle": "-.", "label": "ResNet-50 (ImageNet)"},
}

# Zero-shot baselines for reference lines
ZERO_SHOT_BASELINES = {
    "CLIP zero-shot (clinical)": {"accuracy": 0.314, "color": "#4878CF", "linestyle": ":"},
    "BiomedCLIP zero-shot (clinical)": {"accuracy": 0.423, "color": "#6ACC65", "linestyle": ":"},
}


def plot_data_efficiency_curve(results: dict, output_path: str | Path, metric: str = "accuracy") -> None:
    """Plot accuracy vs k-shot for all models with confidence intervals."""
    fig, ax = plt.subplots(figsize=(6, 4))

    for model_name, style in MODEL_STYLES.items():
        if model_name not in results:
            continue
        model_results = results[model_name]

        k_values = sorted(int(k) for k in model_results.keys())
        means = [model_results[str(k)]["aggregated"][metric]["mean"] for k in k_values]
        ci_lo = [model_results[str(k)]["aggregated"][metric]["ci_lower"] for k in k_values]
        ci_hi = [model_results[str(k)]["aggregated"][metric]["ci_upper"] for k in k_values]

        ax.plot(k_values, means, marker=style["marker"], linestyle=style["linestyle"],
                color=style["color"], label=style["label"], linewidth=1.5, markersize=6)
        ax.fill_between(k_values, ci_lo, ci_hi, alpha=0.15, color=style["color"])

    # Add zero-shot reference lines
    for label, info in ZERO_SHOT_BASELINES.items():
        ax.axhline(y=info["accuracy"], color=info["color"], linestyle=":",
                    alpha=0.5, linewidth=1)
        ax.text(1.2, info["accuracy"] + 0.01, label, fontsize=7, color=info["color"], alpha=0.7)

    ax.set_xlabel("Samples per class (k)")
    ax.set_ylabel("Accuracy")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0.25, 0.80)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_f1_curve(results: dict, output_path: str | Path) -> None:
    """Plot F1 (macro) vs k-shot."""
    fig, ax = plt.subplots(figsize=(6, 4))

    for model_name, style in MODEL_STYLES.items():
        if model_name not in results:
            continue
        model_results = results[model_name]

        k_values = sorted(int(k) for k in model_results.keys())
        means = [model_results[str(k)]["aggregated"]["f1_macro"]["mean"] for k in k_values]
        ci_lo = [model_results[str(k)]["aggregated"]["f1_macro"]["ci_lower"] for k in k_values]
        ci_hi = [model_results[str(k)]["aggregated"]["f1_macro"]["ci_upper"] for k in k_values]

        ax.plot(k_values, means, marker=style["marker"], linestyle=style["linestyle"],
                color=style["color"], label=style["label"], linewidth=1.5, markersize=6)
        ax.fill_between(k_values, ci_lo, ci_hi, alpha=0.15, color=style["color"])

    ax.set_xlabel("Samples per class (k)")
    ax.set_ylabel("F1 Score (macro)")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0.20, 0.80)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_combined_curves(results: dict, output_path: str | Path) -> None:
    """Side-by-side accuracy and F1 curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for metric_idx, (metric, ylabel) in enumerate([
        ("accuracy", "Accuracy"),
        ("f1_macro", "F1 Score (macro)"),
    ]):
        ax = axes[metric_idx]
        for model_name, style in MODEL_STYLES.items():
            if model_name not in results:
                continue
            model_results = results[model_name]
            k_values = sorted(int(k) for k in model_results.keys())
            means = [model_results[str(k)]["aggregated"][metric]["mean"] for k in k_values]
            ci_lo = [model_results[str(k)]["aggregated"][metric]["ci_lower"] for k in k_values]
            ci_hi = [model_results[str(k)]["aggregated"][metric]["ci_upper"] for k in k_values]

            ax.plot(k_values, means, marker=style["marker"], linestyle=style["linestyle"],
                    color=style["color"], label=style["label"], linewidth=1.5, markersize=5)
            ax.fill_between(k_values, ci_lo, ci_hi, alpha=0.15, color=style["color"])

        # Zero-shot baselines on accuracy panel only
        if metric == "accuracy":
            for label, info in ZERO_SHOT_BASELINES.items():
                short_label = label.split(" (")[0]
                ax.axhline(y=info["accuracy"], color=info["color"], linestyle=":",
                            alpha=0.5, linewidth=1)
                ax.text(1.2, info["accuracy"] + 0.008, f"{short_label} zero-shot",
                        fontsize=7, color=info["color"], alpha=0.7)

        ax.set_xlabel("Samples per class (k)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 50])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(0.20, 0.80)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_2"
    result_files = sorted(results_dir.glob("few_shot_*.json"))
    if not result_files:
        print("No results found.")
        return

    with open(result_files[-1]) as f:
        results = json.load(f)

    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    plot_data_efficiency_curve(results, figures_dir / "data_efficiency_accuracy.pdf")
    plot_data_efficiency_curve(results, figures_dir / "data_efficiency_accuracy.png")
    plot_f1_curve(results, figures_dir / "data_efficiency_f1.pdf")
    plot_f1_curve(results, figures_dir / "data_efficiency_f1.png")
    plot_combined_curves(results, figures_dir / "few_shot_combined.pdf")
    plot_combined_curves(results, figures_dir / "few_shot_combined.png")


if __name__ == "__main__":
    main()
