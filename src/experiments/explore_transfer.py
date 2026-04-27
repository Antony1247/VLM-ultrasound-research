"""Visualizations for Experiment 10: Cross-Dataset Transfer to Thyroid.

Figures generated:
  1. zero_shot_comparison.pdf/png  — Acc/F1/AUC bar chart across all zero-shot conditions
  2. few_shot_curves.pdf/png       — k-shot efficiency curve on thyroid
  3. domain_gap.pdf/png            — BUSI vs thyroid accuracy for matched conditions
  4. transfer_summary.pdf/png      — Summary: zero-shot vs few-shot vs M-transfer

Run after run_transfer.py:
    python src/experiments/explore_transfer.py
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

ZS_COLORS = {
    "biomedclip_simple":    "#B0C4DE",
    "biomedclip_clinical":  "#4878CF",
    "biomedclip_attribute": "#6ACC65",
    "clip_simple":          "#FFBBBB",
    "clip_clinical":        "#D65F5F",
}
ZS_LABELS = {
    "biomedclip_simple":    "BiomedCLIP\nSimple",
    "biomedclip_clinical":  "BiomedCLIP\nClinical",
    "biomedclip_attribute": "BiomedCLIP\nAttribute",
    "clip_simple":          "CLIP\nSimple",
    "clip_clinical":        "CLIP\nClinical",
}


def _load_latest(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("transfer_*.json"))
    if not files:
        raise FileNotFoundError(f"No transfer results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def plot_zero_shot_comparison(results: dict, output_path: Path) -> None:
    """Multi-metric bar chart for all zero-shot conditions on thyroid."""
    zs = results.get("zero_shot", {})
    if not zs:
        print("  No zero_shot results.")
        return

    keys = [k for k in ZS_LABELS if k in zs]
    if not keys:
        keys = list(zs.keys())

    metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("auc_roc", "AUC-ROC")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))

    for ax_idx, (metric, ylabel) in enumerate(metrics):
        ax = axes[ax_idx]
        vals = [zs[k].get(metric, 0.0) for k in keys]
        colors = [ZS_COLORS.get(k, "#999999") for k in keys]
        labels = [ZS_LABELS.get(k, k) for k in keys]

        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, min(1.0, max(vals) * 1.45 + 0.05))
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(ylabel)

    fig.suptitle("Zero-Shot Transfer to Thyroid Ultrasound", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_few_shot_curves(results: dict, output_path: Path) -> None:
    """k-shot data efficiency curve on thyroid."""
    fs = results.get("few_shot", {})
    if not fs:
        print("  No few_shot results.")
        return

    k_values = sorted(int(k) for k in fs.keys())
    acc_means, acc_lo, acc_hi = [], [], []
    f1_means = []
    for k in k_values:
        ks = str(k)
        agg = fs[ks].get("aggregated", fs[ks])
        acc_means.append(agg["accuracy"]["mean"])
        acc_lo.append(agg["accuracy"]["ci_lower"])
        acc_hi.append(agg["accuracy"]["ci_upper"])
        f1_means.append(agg["f1_macro"]["mean"])

    # Best zero-shot baseline for reference
    zs = results.get("zero_shot", {})
    best_zs = max(
        (v.get("accuracy", 0) for v in zs.values()), default=None
    )

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(k_values, acc_means, "o-", color="#6ACC65", linewidth=2, markersize=7,
            label="BiomedCLIP probe (accuracy)")
    ax.fill_between(k_values, acc_lo, acc_hi, alpha=0.15, color="#6ACC65")
    ax.plot(k_values, f1_means, "s--", color="#4878CF", linewidth=1.5, markersize=6,
            label="BiomedCLIP probe (F1)")

    if best_zs:
        ax.axhline(best_zs, color="#D65F5F", linestyle=":", linewidth=1.2,
                   label=f"Best zero-shot ({best_zs:.3f})")

    ax.set_xlabel("Samples per class (k)")
    ax.set_ylabel("Score")
    ax.set_xscale("log")
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_title("Few-Shot Adaptation on Thyroid Ultrasound")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_domain_gap(results: dict, output_path: Path,
                    busi_e2_path: Path | None = None) -> None:
    """Side-by-side BUSI vs thyroid accuracy for matched zero-shot conditions."""
    thyroid_zs = results.get("zero_shot", {})

    # Load BUSI zero-shot results from E1 if available
    busi_acc: dict[str, float] = {}
    e1_dir = PROJECT_ROOT / "results" / "experiment_1"
    e1_files = sorted(e1_dir.glob("zero_shot_*.json"))
    if e1_files:
        with open(e1_files[-1]) as f:
            e1 = json.load(f)
        # E1 structure: {model: {prompt_type: {accuracy: ...}}}
        for model in ("clip", "biomedclip"):
            for pt in ("simple", "clinical"):
                key = f"{model}_{pt}"
                model_key = "clip" if model == "clip" else "biomedclip"
                if model_key in e1 and pt in e1[model_key]:
                    busi_acc[key] = e1[model_key][pt].get("accuracy", 0.0)

    matched_keys = [k for k in ZS_LABELS if k in thyroid_zs and k in busi_acc]
    if len(matched_keys) < 2:
        print("  Not enough matched conditions for domain gap plot.")
        return

    x = np.arange(len(matched_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    thyroid_vals = [thyroid_zs[k].get("accuracy", 0) for k in matched_keys]
    busi_vals = [busi_acc[k] for k in matched_keys]
    labels = [ZS_LABELS[k] for k in matched_keys]

    bars1 = ax.bar(x - width / 2, busi_vals, width, label="BUSI (breast)",
                   color="#4878CF", edgecolor="white")
    bars2 = ax.bar(x + width / 2, thyroid_vals, width, label="Thyroid",
                   color="#E8762B", edgecolor="white")

    for bar, v in zip(list(bars1) + list(bars2), busi_vals + thyroid_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, min(1.0, max(busi_vals + thyroid_vals) * 1.35 + 0.05))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Domain Gap: BUSI vs Thyroid (Zero-Shot Accuracy)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def plot_transfer_summary(results: dict, output_path: Path) -> None:
    """Summary bar chart: best zero-shot, few-shot k=5/20, M-transfer."""
    # Best zero-shot
    zs = results.get("zero_shot", {})
    best_zs_acc = max((v.get("accuracy", 0) for v in zs.values()), default=None)
    best_zs_label = max(zs, key=lambda k: zs[k].get("accuracy", 0), default=None)

    # Few-shot
    fs = results.get("few_shot", {})
    fs_entries = {}
    for k in [5, 10, 20]:
        ks = str(k)
        if ks in fs:
            agg = fs[ks].get("aggregated", fs[ks])
            fs_entries[f"k={k}"] = agg["accuracy"]["mean"]

    # M-transfer
    tr = results.get("busi_adapter_transfer", {})
    m_transfer = tr.get("m_transfer", {}).get("accuracy")
    id_baseline = tr.get("identity_baseline", {}).get("accuracy")

    bars_data: list[tuple[str, float, str]] = []
    if best_zs_acc is not None:
        lbl = ZS_LABELS.get(best_zs_label, best_zs_label) if best_zs_label else "Best ZS"
        bars_data.append((f"Best ZS\n({lbl})", best_zs_acc, "#D65F5F"))
    for k_label, val in fs_entries.items():
        bars_data.append((f"Probe\n{k_label}", val, "#6ACC65"))
    if id_baseline is not None:
        bars_data.append(("Identity\nadapter", id_baseline, "#B47CC7"))
    if m_transfer is not None:
        bars_data.append(("M-transfer\n(BUSI→Thyroid)", m_transfer, "#4878CF"))

    if not bars_data:
        print("  Not enough data for transfer_summary.")
        return

    labels, vals, colors = zip(*bars_data)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.1), 4))
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Accuracy (Thyroid test set)")
    ax.set_ylim(0, min(1.0, max(vals) * 1.35 + 0.05))
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Transfer to Thyroid — Summary of All Methods")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_10"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    try:
        results = _load_latest(results_dir)
    except FileNotFoundError as e:
        print(e)
        return

    if "error" in results:
        print(f"Experiment failed: {results['error']}")
        return

    for fmt in ("pdf", "png"):
        plot_zero_shot_comparison(results, figures_dir / f"zero_shot_comparison.{fmt}")
        plot_few_shot_curves(results, figures_dir / f"few_shot_curves.{fmt}")
        plot_domain_gap(results, figures_dir / f"domain_gap.{fmt}")
        plot_transfer_summary(results, figures_dir / f"transfer_summary.{fmt}")

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
