"""Publication-quality visualization for experiment results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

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


def plot_zero_shot_comparison(
    results: dict,
    output_path: str | Path,
    figsize: tuple[float, float] = (7, 3.5),
) -> None:
    """Bar chart comparing models x prompt types for accuracy and AUC."""
    models = list(results.keys())
    prompt_types = list(results[models[0]].keys())

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    x = np.arange(len(prompt_types))
    width = 0.3
    colors = ["#4878CF", "#6ACC65"]

    for metric_idx, (metric, title) in enumerate([
        ("accuracy", "Accuracy"),
        ("auc_roc", "AUC-ROC"),
    ]):
        ax = axes[metric_idx]
        for i, model in enumerate(models):
            values = [results[model][pt][metric] for pt in prompt_types]
            bars = ax.bar(x + i * width, values, width, label=model.upper(), color=colors[i])
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

        ax.set_xlabel("Prompt Type")
        ax.set_ylabel(title)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels([pt.capitalize() for pt in prompt_types])
        ax.set_ylim(0, 1.0)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_confusion_matrices(
    results: dict,
    class_names: list[str],
    output_path: str | Path,
    figsize: tuple[float, float] = (14, 4.5),
) -> None:
    """Plot confusion matrices for all model/prompt combinations."""
    models = list(results.keys())
    prompt_types = list(results[models[0]].keys())
    n_cols = len(prompt_types)
    n_rows = len(models)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    for i, model in enumerate(models):
        for j, pt in enumerate(prompt_types):
            ax = axes[i, j] if n_rows > 1 else axes[j]
            cm = np.array(results[model][pt]["confusion_matrix"])

            # Normalize by row (true labels)
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            cm_norm = np.nan_to_num(cm_norm)

            sns.heatmap(
                cm_norm,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names if j == 0 else False,
                ax=ax,
                vmin=0,
                vmax=1,
                cbar=j == n_cols - 1,
                square=True,
            )
            ax.set_title(f"{model.upper()} — {pt.capitalize()}")
            if i == n_rows - 1:
                ax.set_xlabel("Predicted")
            if j == 0:
                ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_per_class_recall(
    results: dict,
    class_names: list[str],
    output_path: str | Path,
    figsize: tuple[float, float] = (7, 3.5),
) -> None:
    """Grouped bar chart showing per-class recall for each model/prompt combo."""
    models = list(results.keys())
    # Use the best prompt type for each model
    best_configs = []
    for model in models:
        best_pt = max(
            results[model],
            key=lambda pt: results[model][pt]["accuracy"],
        )
        best_configs.append((model, best_pt))

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(class_names))
    width = 0.3
    colors = ["#4878CF", "#6ACC65"]

    for i, (model, pt) in enumerate(best_configs):
        cm = np.array(results[model][pt]["confusion_matrix"])
        recall = np.diag(cm) / cm.sum(axis=1)
        recall = np.nan_to_num(recall)
        bars = ax.bar(
            x + i * width, recall, width,
            label=f"{model.upper()} ({pt})", color=colors[i],
        )
        for bar, val in zip(bars, recall):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Class")
    ax.set_ylabel("Recall")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([c.capitalize() for c in class_names])
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")
