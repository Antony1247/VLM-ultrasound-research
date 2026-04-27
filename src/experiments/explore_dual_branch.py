"""Generate visualizations for Experiment 4B: Dual-Branch Few-Shot Probe.

Plots produced:
  1. Accuracy vs k — dual-branch vs single-branch baseline (Exp 2 biomedclip_probe)
  2. F1 vs k — same comparison
  3. Accuracy gain over single-branch at each k
  4. t-SNE of full vs masked embeddings coloured by class (requires recomputation)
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

CLASS_NAMES = ["benign", "malignant", "normal"]
CLASS_COLORS = {"benign": "#2ca02c", "malignant": "#d62728", "normal": "#4878CF"}

DUAL_STYLE = {"color": "#e377c2", "marker": "D", "linestyle": "-", "label": "Dual-branch (full + masked)"}
SINGLE_STYLE = {"color": "#6ACC65", "marker": "o", "linestyle": "--", "label": "Single-branch (BiomedCLIP)"}

K_VALUES = [1, 5, 10, 20, 50]


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_latest(results_dir: Path, glob: str) -> dict:
    files = sorted(results_dir.glob(glob))
    if not files:
        raise FileNotFoundError(f"No files matching {glob} in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def load_dual_branch_results() -> dict:
    """Load experiment_b_dual_branch_fewshot from the latest Exp 4 result file."""
    data = _load_latest(PROJECT_ROOT / "results" / "experiment_4", "improved_*.json")
    return data["experiment_b_dual_branch_fewshot"]


def load_single_branch_results() -> dict:
    """Load biomedclip_probe from the latest Exp 2 result file as the baseline."""
    data = _load_latest(PROJECT_ROOT / "results" / "experiment_2", "few_shot_*.json")
    return data.get("biomedclip_probe", {})


def _get_metric(results: dict, k: int, metric: str):
    """Return (mean, ci_lower, ci_upper) for a given k and metric."""
    entry = results.get(str(k), {})
    if not entry:
        return None, None, None
    agg = entry.get("aggregated", entry)  # Exp 2 nests under "aggregated"
    m = agg.get(metric, {})
    return m.get("mean"), m.get("ci_lower"), m.get("ci_upper")


# ── Plot 1 & 2: Accuracy / F1 curves ─────────────────────────────────────────

def plot_metric_curve(
    dual: dict,
    single: dict,
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))

    for results, style in [(dual, DUAL_STYLE), (single, SINGLE_STYLE)]:
        ks, means, lo, hi = [], [], [], []
        for k in K_VALUES:
            m, cl, ch = _get_metric(results, k, metric)
            if m is None:
                continue
            ks.append(k)
            means.append(m)
            lo.append(cl)
            hi.append(ch)

        if not ks:
            continue

        ax.plot(ks, means, marker=style["marker"], linestyle=style["linestyle"],
                color=style["color"], label=style["label"], linewidth=1.5, markersize=6)
        ax.fill_between(ks, lo, hi, alpha=0.15, color=style["color"])

    ax.set_xlabel("Samples per class (k)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0.25, 0.85)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ── Plot 3: Accuracy gain over single-branch ──────────────────────────────────

def plot_accuracy_gain(dual: dict, single: dict, output_path: Path) -> None:
    """Bar chart of (dual accuracy - single accuracy) at each k."""
    ks, gains, errors = [], [], []

    for k in K_VALUES:
        d_mean, d_lo, d_hi = _get_metric(dual, k, "accuracy")
        s_mean, s_lo, s_hi = _get_metric(single, k, "accuracy")
        if d_mean is None or s_mean is None:
            continue
        ks.append(k)
        gains.append(d_mean - s_mean)
        # Propagate CI half-widths in quadrature for error bars
        d_err = (d_hi - d_lo) / 2
        s_err = (s_hi - s_lo) / 2
        errors.append(np.sqrt(d_err**2 + s_err**2))

    if not ks:
        print("Not enough data for gain plot.")
        return

    colors = ["#2ca02c" if g >= 0 else "#d62728" for g in gains]
    x = np.arange(len(ks))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(x, gains, color=colors, edgecolor="white", width=0.5)
    ax.errorbar(x, gains, yerr=errors, fmt="none", color="black", capsize=4, linewidth=1)
    ax.axhline(0, color="black", linewidth=0.8)

    for bar, g in zip(bars, gains):
        va = "bottom" if g >= 0 else "top"
        offset = 0.003 if g >= 0 else -0.003
        ax.text(bar.get_x() + bar.get_width() / 2, g + offset,
                f"{g:+.3f}", ha="center", va=va, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylabel("Accuracy gain\n(dual − single)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ── Plot 4: Combined accuracy + F1 side-by-side ───────────────────────────────

def plot_combined(dual: dict, single: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, metric, ylabel in zip(
        axes,
        ["accuracy", "f1_macro"],
        ["Accuracy", "F1 Score (macro)"],
    ):
        for results, style in [(dual, DUAL_STYLE), (single, SINGLE_STYLE)]:
            ks, means, lo, hi = [], [], [], []
            for k in K_VALUES:
                m, cl, ch = _get_metric(results, k, metric)
                if m is None:
                    continue
                ks.append(k)
                means.append(m)
                lo.append(cl)
                hi.append(ch)

            if not ks:
                continue

            ax.plot(ks, means, marker=style["marker"], linestyle=style["linestyle"],
                    color=style["color"], label=style["label"], linewidth=1.5, markersize=5)
            ax.fill_between(ks, lo, hi, alpha=0.15, color=style["color"])

        ax.set_xlabel("Samples per class (k)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_xticks(K_VALUES)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(0.25, 0.85)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("Experiment 4B — Dual-Branch vs Single-Branch Few-Shot", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ── Plot 5: t-SNE of full vs masked embeddings ────────────────────────────────

def plot_tsne_embeddings(output_path: Path) -> None:
    """Recompute embeddings and plot t-SNE for full image vs masked crop."""
    try:
        from sklearn.manifold import TSNE
        import torch
        from torch.utils.data import DataLoader
    except ImportError:
        print("sklearn or torch not available — skipping t-SNE plot.")
        return

    from src.data.datasets import BUSIDataset
    from src.data.masked_dataset import MaskedBUSIDataset
    from src.data.few_shot import get_train_test_indices
    from src.models.ensemble_clip import DualBranchBiomedCLIP

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )

    busi_root = Path.home() / "var/data/busi/Dataset_BUSI_with_GT"
    if not busi_root.exists():
        print(f"BUSI dataset not found at {busi_root} — skipping t-SNE plot.")
        return

    print("Loading model for t-SNE...")
    model = DualBranchBiomedCLIP(combination="weighted", alpha=0.35, device=device)
    model.set_prompts({cls: cls for cls in CLASS_NAMES})  # dummy prompts for encode_image

    full_ds_raw = BUSIDataset(busi_root)
    _, test_idx = get_train_test_indices(full_ds_raw.labels, test_size=0.2, seed=42)

    dual_ds = MaskedBUSIDataset(
        busi_root,
        transform=model.preprocess,
        dual_branch=True,
        indices=test_idx,
    )

    def collate(batch):
        full = torch.stack([b["image"] for b in batch])
        masked = torch.stack([b["masked_image"] for b in batch])
        labels = torch.tensor([b["label"] for b in batch])
        return full, masked, labels

    loader = DataLoader(dual_ds, batch_size=32, shuffle=False, collate_fn=collate)

    full_embs, masked_embs, all_labels = [], [], []
    print("Extracting embeddings for t-SNE...")
    for full_imgs, masked_imgs, labels in loader:
        with torch.no_grad():
            import torch.nn.functional as F
            f = F.normalize(model.model.encode_image(full_imgs.to(device)), dim=-1)
            m = F.normalize(model.model.encode_image(masked_imgs.to(device)), dim=-1)
        full_embs.append(f.cpu().numpy())
        masked_embs.append(m.cpu().numpy())
        all_labels.extend(labels.numpy())

    full_embs = np.concatenate(full_embs)
    masked_embs = np.concatenate(masked_embs)
    all_labels = np.array(all_labels)

    print("Running t-SNE (this may take a moment)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    combined = np.concatenate([full_embs, masked_embs])
    coords = tsne.fit_transform(combined)
    n = len(full_embs)
    full_coords = coords[:n]
    masked_coords = coords[n:]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    titles = ["Full image embeddings", "Masked crop embeddings"]
    for ax, emb_coords, title in zip(axes, [full_coords, masked_coords], titles):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            mask = all_labels == cls_idx
            ax.scatter(
                emb_coords[mask, 0], emb_coords[mask, 1],
                c=CLASS_COLORS[cls_name], label=cls_name.capitalize(),
                s=18, alpha=0.65, edgecolors="none",
            )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=8, markerscale=1.5)

    plt.suptitle("t-SNE: Full Image vs Masked Crop Embeddings (test set)", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    figures_dir = PROJECT_ROOT / "results" / "experiment_4" / "figures_4b"
    figures_dir.mkdir(parents=True, exist_ok=True)

    try:
        dual = load_dual_branch_results()
    except FileNotFoundError as e:
        print(f"Experiment 4 results not found: {e}")
        print("Run src/experiments/run_improved.py first.")
        return

    try:
        single = load_single_branch_results()
    except FileNotFoundError:
        print("Experiment 2 results not found — single-branch baseline will be omitted.")
        single = {}

    plot_metric_curve(dual, single, "accuracy", "Accuracy",
                      figures_dir / "accuracy_curve.png")
    plot_metric_curve(dual, single, "accuracy", "Accuracy",
                      figures_dir / "accuracy_curve.pdf")

    plot_metric_curve(dual, single, "f1_macro", "F1 Score (macro)",
                      figures_dir / "f1_curve.png")
    plot_metric_curve(dual, single, "f1_macro", "F1 Score (macro)",
                      figures_dir / "f1_curve.pdf")

    plot_accuracy_gain(dual, single, figures_dir / "accuracy_gain.png")
    plot_accuracy_gain(dual, single, figures_dir / "accuracy_gain.pdf")

    plot_combined(dual, single, figures_dir / "combined.png")
    plot_combined(dual, single, figures_dir / "combined.pdf")

    plot_tsne_embeddings(figures_dir / "tsne_embeddings.png")
    plot_tsne_embeddings(figures_dir / "tsne_embeddings.pdf")


if __name__ == "__main__":
    main()
