"""Visualizations for Experiment 6: LLM Attribute-Specific Prompts.

Figures generated:
  1. zero_shot_comparison.pdf/png  — Acc/F1/AUC bar chart across prompt types
  2. few_shot_curves.pdf/png       — Efficiency curves: plain probe vs attr-init probe
  3. attribute_ablation.pdf/png    — Accuracy vs number of attributes per class
  4. prompt_gain.pdf/png           — Δ accuracy: attribute vs clinical prompts

Run after run_llm_prompts.py:
    python src/experiments/explore_llm_prompts.py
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

PROMPT_COLORS = {
    "zero_shot_simple": "#B47CC7",
    "zero_shot_clinical": "#4878CF",
    "zero_shot_attribute": "#6ACC65",
}
PROMPT_LABELS = {
    "zero_shot_simple": "Simple\n(single label)",
    "zero_shot_clinical": "Clinical\n(BI-RADS)",
    "zero_shot_attribute": "Attribute\n(DATViL-style)",
}
PROBE_COLORS = {
    "probe_plain": "#4878CF",
    "probe_attr_init": "#6ACC65",
}
PROBE_LABELS = {
    "probe_plain": "Linear probe (plain)",
    "probe_attr_init": "Linear probe (attr-init)",
}


def _load_latest(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("llm_prompts_*.json"))
    if not files:
        raise FileNotFoundError(f"No llm_prompts results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def plot_zero_shot_comparison(results: dict, output_path: Path) -> None:
    """Multi-metric bar chart: simple vs clinical vs attribute zero-shot."""
    zs_keys = ["zero_shot_simple", "zero_shot_clinical", "zero_shot_attribute"]
    present = [k for k in zs_keys if k in results]
    if not present:
        print("  No zero-shot results found.")
        return

    metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("auc_roc", "AUC-ROC")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))

    for ax_idx, (metric, ylabel) in enumerate(metrics):
        ax = axes[ax_idx]
        vals = [results[k].get(metric, 0.0) for k in present]
        colors = [PROMPT_COLORS[k] for k in present]
        labels = [PROMPT_LABELS[k] for k in present]
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, min(1.0, max(vals) * 1.5 + 0.05))
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(ylabel)

    fig.suptitle("Zero-Shot BiomedCLIP: Prompt Type Comparison", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_few_shot_curves(results: dict, output_path: Path) -> None:
    """Data efficiency curves for plain probe vs attribute-init probe."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax_idx, (metric, ylabel) in enumerate([("accuracy", "Accuracy"),
                                                ("f1_macro", "Macro-F1")]):
        ax = axes[ax_idx]
        for probe_key, style in PROBE_COLORS.items():
            if probe_key not in results:
                continue
            probe_data = results[probe_key]
            k_values = sorted(int(k) for k in probe_data.keys())
            means, ci_lo, ci_hi = [], [], []
            for k in k_values:
                ks = str(k)
                if metric in probe_data[ks]:
                    m = probe_data[ks][metric]
                    means.append(m["mean"])
                    ci_lo.append(m["ci_lower"])
                    ci_hi.append(m["ci_upper"])
                else:
                    means.append(0); ci_lo.append(0); ci_hi.append(0)
            marker = "o" if probe_key == "probe_plain" else "s"
            ls = "--" if probe_key == "probe_plain" else "-"
            ax.plot(k_values, means, marker=marker, linestyle=ls,
                    color=style, label=PROBE_LABELS[probe_key], linewidth=1.5, markersize=6)
            ax.fill_between(k_values, ci_lo, ci_hi, alpha=0.15, color=style)

        # Zero-shot reference lines
        for zs_key, zs_color in [("zero_shot_clinical", "#4878CF"),
                                   ("zero_shot_attribute", "#6ACC65")]:
            if zs_key in results and metric in results[zs_key]:
                val = results[zs_key][metric]
                lbl = "clinical ZS" if "clinical" in zs_key else "attribute ZS"
                ax.axhline(val, color=zs_color, linestyle=":", alpha=0.5, linewidth=1)
                ax.text(1.2, val + 0.01, lbl, fontsize=7, color=zs_color, alpha=0.7)

        ax.set_xlabel("Samples per class (k)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 50])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_title(ylabel)

    fig.suptitle("Few-Shot: Plain Probe vs Attribute-Init Probe (BiomedCLIP)", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_attribute_ablation(results: dict, output_path: Path) -> None:
    """Accuracy vs number of attributes per class (zero-shot)."""
    abl = results.get("attribute_ablation", {})
    if not abl:
        print("  No attribute_ablation results found.")
        return

    n_attrs = sorted(int(k.replace("n_attrs_", "")) for k in abl.keys())
    acc_vals = [abl[f"n_attrs_{n}"]["zero_shot_acc"] for n in n_attrs]
    f1_vals = [abl[f"n_attrs_{n}"]["zero_shot_f1"] for n in n_attrs]

    # Also show clinical baseline for reference
    clinical_acc = results.get("zero_shot_clinical", {}).get("accuracy")
    attr10_acc = results.get("zero_shot_attribute", {}).get("accuracy")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(n_attrs, acc_vals, "o-", color="#6ACC65", linewidth=2, markersize=7,
            label="Attribute prompts (accuracy)")
    ax.plot(n_attrs, f1_vals, "s--", color="#4878CF", linewidth=1.5, markersize=6,
            label="Attribute prompts (F1)")

    if clinical_acc is not None:
        ax.axhline(clinical_acc, color="#D65F5F", linestyle=":", linewidth=1.2,
                   label=f"Clinical single prompt ({clinical_acc:.3f})")

    ax.set_xlabel("Attributes per class (N)")
    ax.set_ylabel("Score")
    ax.set_xticks(n_attrs)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_title("Zero-Shot Accuracy vs. Number of Attribute Prompts")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_prompt_gain_summary(results: dict, output_path: Path) -> None:
    """Summary figure: gain from attribute prompts over clinical baseline."""
    conditions = {
        "ZS Simple": ("zero_shot_simple", "accuracy"),
        "ZS Clinical": ("zero_shot_clinical", "accuracy"),
        "ZS Attribute": ("zero_shot_attribute", "accuracy"),
    }
    # Add few-shot at k=5 and k=20 if available
    for probe_key, probe_label in [("probe_plain", "Probe (plain)"),
                                    ("probe_attr_init", "Probe (attr-init)")]:
        for k in [5, 20]:
            ks = str(k)
            if probe_key in results and ks in results[probe_key]:
                conditions[f"{probe_label}\nk={k}"] = (f"{probe_key}_{ks}", "accuracy")

    labels, vals = [], []
    for label, (key, metric) in conditions.items():
        if "_" in key and key not in results:
            # Nested: probe_plain_5 → results["probe_plain"]["5"]["accuracy"]
            parts = key.rsplit("_", 1)
            if len(parts) == 2 and parts[0] in results:
                ks = parts[1]
                if ks in results[parts[0]]:
                    v = results[parts[0]][ks].get(metric, {}).get("mean")
                    if v is not None:
                        labels.append(label)
                        vals.append(v)
        elif key in results:
            v = results[key].get(metric)
            if v is not None:
                labels.append(label)
                vals.append(v)

    if not labels:
        print("  Not enough data for prompt_gain_summary.")
        return

    colors = ["#B47CC7", "#4878CF", "#6ACC65"] + ["#4878CF", "#6ACC65"] * 4
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.1), 4))
    bars = ax.bar(labels, vals, color=colors[:len(labels)], edgecolor="white", width=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # Clinical baseline dashed line
    if "ZS Clinical" in labels:
        clinical_val = vals[labels.index("ZS Clinical")]
        ax.axhline(clinical_val, color="#4878CF", linestyle="--", alpha=0.4, linewidth=1)

    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, min(1.0, max(vals) * 1.35 + 0.05))
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Accuracy Summary — All Prompt Conditions")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_6"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    try:
        results = _load_latest(results_dir)
    except FileNotFoundError as e:
        print(e)
        return

    for fmt in ("pdf", "png"):
        plot_zero_shot_comparison(results, figures_dir / f"zero_shot_comparison.{fmt}")
        plot_few_shot_curves(results, figures_dir / f"few_shot_curves.{fmt}")
        plot_attribute_ablation(results, figures_dir / f"attribute_ablation.{fmt}")
        plot_prompt_gain_summary(results, figures_dir / f"prompt_gain_summary.{fmt}")

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
