"""Visualizations for mask-guided experiments.

Figures generated:
  1. probe_accuracy.pdf/png           — Line chart: 4 probes across k values
  2. adapter_comparison.pdf/png       — Bar chart: CLS probe vs DualAdapter vs MaskGuided
  3. localization_metrics.pdf/png     — Bar chart: IoU, Dice, PG for MaskGuided adapter
  4. training_loss.pdf/png            — Loss curves (cls + loc) from adapter training
  5. sample_masks.pdf/png             — Grid: image | GT mask | predicted mask | overlay
  6. similarity_vs_adapter.pdf/png    — Bar chart: raw patch-text sim vs trained adapter localization

Run after both run_patch_probe.py and run_mask_guided.py:
    python src/mask_guided/visualize.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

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

PROBE_COLORS = {
    "cls_768": "#4878CF",
    "cls_512": "#6ACC65",
    "patch_pooled": "#D65F5F",
    "patch_proj_pooled": "#B47CC7",
}
PROBE_LABELS = {
    "cls_768": "CLS (768, ViT)",
    "cls_512": "CLS (512, CLIP)",
    "patch_pooled": "Patch pooled (768)",
    "patch_proj_pooled": "Patch pooled (512)",
}
MODEL_COLORS = {
    "cls_probe": "#4878CF",
    "dual_adapter": "#D65F5F",
    "mask_guided": "#6ACC65",
}
MODEL_LABELS = {
    "cls_probe": "CLS Linear\nProbe",
    "dual_adapter": "Dual\nAdapter",
    "mask_guided": "Mask-Guided\nAdapter",
}


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def _load_latest(results_dir: Path, prefix: str) -> dict:
    files = sorted(results_dir.glob(f"{prefix}_*.json"))
    if not files:
        raise FileNotFoundError(f"No {prefix} results in {results_dir}")
    with open(files[-1]) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 1: Probe accuracy across k
# ---------------------------------------------------------------------------

def plot_probe_accuracy(probes: dict, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))

    for feat_key, color in PROBE_COLORS.items():
        if feat_key not in probes:
            continue
        k_data = probes[feat_key]
        ks = sorted(int(k) for k in k_data.keys())
        means = [k_data[str(k)]["mean"] for k in ks]
        stds = [k_data[str(k)]["std"] for k in ks]

        ax.errorbar(
            ks, means, yerr=stds, label=PROBE_LABELS[feat_key],
            color=color, marker="o", capsize=3, linewidth=1.5, markersize=5,
        )

    ax.set_xlabel("k (shots per class)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Linear Probe Accuracy: CLS vs Patch Tokens")
    ax.set_xticks(ks)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_ylim(0.3, 0.85)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Figure 2: Adapter classification comparison
# ---------------------------------------------------------------------------

def plot_adapter_comparison(aggregated: dict, output_path: Path) -> None:
    models = [m for m in ("cls_probe", "dual_adapter", "mask_guided") if m in aggregated]
    means = [aggregated[m]["mean_accuracy"] for m in models]
    stds = [aggregated[m]["std_accuracy"] for m in models]
    labels = [MODEL_LABELS[m] for m in models]
    colors = [MODEL_COLORS[m] for m in models]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, means, color=colors, edgecolor="white", width=0.5,
                  yerr=stds, capsize=5, error_kw={"elinewidth": 1.5})
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Accuracy (k=20)")
    ax.set_ylim(0, min(1.0, max(means) * 1.4 + 0.05))
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Classification Accuracy: Adapter Comparison")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Figure 3: Localization metrics for MaskGuided adapter
# ---------------------------------------------------------------------------

def plot_localization_metrics(per_seed: list, output_path: Path) -> None:
    seeds_loc = [
        s["mask_guided"]["localization"]
        for s in per_seed
        if "localization" in s.get("mask_guided", {})
    ]
    if not seeds_loc:
        print("No localization data — skipping")
        return

    metrics = {
        "IoU": ([s["mean_iou"] for s in seeds_loc], "#4878CF"),
        "Dice": ([s["mean_dice"] for s in seeds_loc], "#6ACC65"),
        "Pointing\nGame": ([s["pointing_game_acc"] for s in seeds_loc], "#D65F5F"),
    }

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(metrics))
    means = [np.mean(v[0]) for v in metrics.values()]
    stds = [np.std(v[0]) for v in metrics.values()]
    colors = [v[1] for v in metrics.values()]

    bars = ax.bar(list(metrics.keys()), means, color=colors, edgecolor="white",
                  width=0.5, yerr=stds, capsize=5, error_kw={"elinewidth": 1.5})
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Mask-Guided Adapter: Localization Metrics (k=20)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Figure 4: Training loss curves
# ---------------------------------------------------------------------------

def plot_training_loss(adapter_results: dict, output_path: Path) -> None:
    """Plot per-seed training loss from the adapter results.

    Since we only store final_loss in the JSON, we re-show per-seed final
    losses as grouped bars (total, cls, loc).
    """
    per_seed = adapter_results["per_seed"]
    seeds_with_loss = [
        s for s in per_seed
        if "final_loss" in s.get("mask_guided", {})
    ]
    if not seeds_with_loss:
        print("No training loss data — skipping")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    n_seeds = len(seeds_with_loss)
    x = np.arange(n_seeds)
    width = 0.25

    totals = [s["mask_guided"]["final_loss"]["total"] for s in seeds_with_loss]
    cls_vals = [s["mask_guided"]["final_loss"]["cls"] for s in seeds_with_loss]
    loc_vals = [s["mask_guided"]["final_loss"]["loc"] for s in seeds_with_loss]
    seed_labels = [f"Seed {s['seed']}" for s in seeds_with_loss]

    ax.bar(x - width, totals, width, label="Total", color="#4878CF", edgecolor="white")
    ax.bar(x, cls_vals, width, label="L_cls", color="#6ACC65", edgecolor="white")
    ax.bar(x + width, loc_vals, width, label="L_loc", color="#D65F5F", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(seed_labels)
    ax.set_ylabel("Loss (final epoch)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Mask-Guided Adapter: Final Training Losses")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Figure 5: Sample mask predictions (image | GT | predicted | overlay)
# ---------------------------------------------------------------------------

def plot_sample_masks(output_path: Path, n_samples: int = 6) -> None:
    """Generate predicted masks for a few test images and show alongside GT.

    This re-runs inference on a small set of images to produce visual output.
    """
    import yaml
    from src.data.datasets import BUSIDataset
    from src.data.few_shot import get_train_test_indices, sample_k_shot
    from src.data.masked_dataset import _find_mask_path
    from src.models.clip_model import BiomedCLIPZeroShot
    from src.mask_guided.patch_probe import extract_tokens, project_to_clip_space
    from src.mask_guided.mask_guided_adapter import MaskGuidedAdapter

    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device("cpu")  # keep it simple for viz
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    img_size = config["data"]["image_size"]

    clip_model = BiomedCLIPZeroShot(device=device)
    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    # Text features
    prompts = config["prompts"]["busi"]["clinical"]
    tokens = clip_model.tokenizer(list(prompts.values())).to(device)
    with torch.no_grad():
        text_features = clip_model.model.encode_text(tokens)
        text_features = F.normalize(text_features, dim=-1)
    text_np = text_features.cpu().numpy()

    # Train a quick adapter (seed=0, k=20)
    train_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=train_idx)
    train_labels = [full_ds.labels[i] for i in train_idx]
    k_idx = sample_k_shot(train_labels, k=20, seed=0)

    # Extract train features with masks
    from src.mask_guided.run_mask_guided import extract_features_with_masks, downsample_mask
    train_feats = extract_features_with_masks(
        clip_model, train_ds, full_ds, train_idx, device
    )
    k_has_mask = [i for i in k_idx if train_feats["has_mask"][i]]

    mga = MaskGuidedAdapter(embed_dim=512, patch_dim=768, num_classes=3)
    mga.fit(
        train_feats["cls_512"][k_has_mask],
        train_feats["patch_768"][k_has_mask],
        train_feats["labels"][k_has_mask],
        train_feats["masks_14"][k_has_mask],
        text_np,
        epochs=150, lr=2e-4, lambda_loc=1.0, device=device,
    )

    # Find test images with masks
    test_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=test_idx)
    candidates = []
    for local_i in range(len(test_ds)):
        global_i = test_idx[local_i]
        img_path, label = full_ds._samples[global_i]
        mask_path = _find_mask_path(img_path)
        if mask_path is not None:
            gt = np.array(Image.open(mask_path).convert("L").resize(
                (img_size, img_size), Image.NEAREST
            )) > 0
            if gt.any():
                candidates.append((local_i, global_i, img_path, label, gt))
    if not candidates:
        print("No masked test images found — skipping sample masks")
        return

    # Pick diverse samples (one per class if possible)
    selected = []
    for target_class in range(3):
        class_cands = [c for c in candidates if c[3] == target_class]
        if class_cands:
            selected.extend(class_cands[:max(1, n_samples // 3)])
    selected = selected[:n_samples]

    # Generate predictions
    fig, axes = plt.subplots(len(selected), 4, figsize=(12, 3 * len(selected)))
    if len(selected) == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Ultrasound Image", "Ground Truth Mask", "Predicted Mask", "Overlay"]

    for row, (local_i, global_i, img_path, label, gt_mask) in enumerate(selected):
        sample = test_ds[local_i]
        img_tensor = sample["image"].unsqueeze(0).to(device)

        cls_tok, patch_tok = extract_tokens(clip_model, img_tensor, device)
        cls_proj = F.normalize(project_to_clip_space(clip_model, cls_tok), dim=-1)

        _, mask_probs = mga.predict_with_masks(cls_proj, patch_tok, text_features)
        pred_14 = mask_probs[0]  # (14, 14)

        # Upsample
        pred_pil = Image.fromarray((pred_14 * 255).astype(np.uint8)).resize(
            (img_size, img_size), Image.BILINEAR
        )
        pred_heatmap = np.array(pred_pil, dtype=np.float32) / 255.0

        # Original image
        raw_img = Image.open(img_path).convert("RGB").resize((img_size, img_size))
        raw_arr = np.array(raw_img)

        class_name = BUSIDataset.CLASS_NAMES[label]

        # Col 0: original image
        axes[row, 0].imshow(raw_arr)
        axes[row, 0].set_ylabel(f"{class_name}", fontsize=10, fontweight="bold")

        # Col 1: GT mask
        axes[row, 1].imshow(gt_mask, cmap="Reds", vmin=0, vmax=1)

        # Col 2: predicted mask heatmap
        axes[row, 2].imshow(pred_heatmap, cmap="hot", vmin=0, vmax=1)

        # Col 3: overlay
        overlay = raw_arr.copy().astype(np.float32)
        mask_rgb = np.zeros_like(overlay)
        mask_rgb[:, :, 0] = pred_heatmap * 255  # red channel
        overlay = 0.6 * overlay + 0.4 * mask_rgb
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        axes[row, 3].imshow(overlay)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=10)

    fig.suptitle("Mask-Guided Adapter: Predicted vs Ground Truth Lesion Masks (k=20)",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Figure 6: Patch-text similarity vs trained adapter localization
# ---------------------------------------------------------------------------

def plot_similarity_vs_adapter(
    sim_loc: dict, adapter_loc: dict, output_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))

    metrics = ["IoU", "Dice", "Pointing Game"]
    sim_vals = [
        sim_loc.get("mean_iou", 0),
        sim_loc.get("mean_dice", 0),
        sim_loc.get("pointing_game_acc", 0),
    ]
    adapter_vals = [
        adapter_loc.get("mean_iou", 0),
        adapter_loc.get("mean_dice", 0),  # not stored in aggregated, compute from seeds
        adapter_loc.get("pointing_game_acc", 0),
    ]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x - width / 2, sim_vals, width, label="Patch-Text Similarity\n(no training)",
                   color="#B47CC7", edgecolor="white")
    bars2 = ax.bar(x + width / 2, adapter_vals, width, label="Mask-Guided Adapter\n(trained)",
                   color="#6ACC65", edgecolor="white")

    for bars in [bars1, bars2]:
        for bar in bars:
            v = bar.get_height()
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Localization: Raw Similarity vs Trained Adapter")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    probe_dir = PROJECT_ROOT / "results" / "mask_guided" / "patch_probe"
    adapter_dir = PROJECT_ROOT / "results" / "mask_guided" / "adapter"
    figures_dir = PROJECT_ROOT / "results" / "mask_guided" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    try:
        probe_results = _load_latest(probe_dir, "patch_probe")
    except FileNotFoundError as e:
        print(e)
        probe_results = None

    try:
        adapter_results = _load_latest(adapter_dir, "mask_guided")
    except FileNotFoundError as e:
        print(e)
        adapter_results = None

    for fmt in ("pdf", "png"):
        # Fig 1: Probe accuracy
        if probe_results:
            plot_probe_accuracy(
                probe_results["probes"],
                figures_dir / f"probe_accuracy.{fmt}",
            )

        # Fig 2: Adapter comparison
        if adapter_results:
            plot_adapter_comparison(
                adapter_results["aggregated"],
                figures_dir / f"adapter_comparison.{fmt}",
            )

        # Fig 3: Localization metrics
        if adapter_results:
            plot_localization_metrics(
                adapter_results["per_seed"],
                figures_dir / f"localization_metrics.{fmt}",
            )

        # Fig 4: Training loss
        if adapter_results:
            plot_training_loss(
                adapter_results,
                figures_dir / f"training_loss.{fmt}",
            )

        # Fig 6: Similarity vs adapter localization
        if probe_results and adapter_results:
            sim_loc = probe_results.get("similarity_localization", {})
            # Average adapter localization across seeds
            adapter_seeds = [
                s["mask_guided"]["localization"]
                for s in adapter_results["per_seed"]
                if "localization" in s.get("mask_guided", {})
            ]
            if sim_loc and adapter_seeds:
                adapter_avg = {
                    "mean_iou": float(np.mean([s["mean_iou"] for s in adapter_seeds])),
                    "mean_dice": float(np.mean([s["mean_dice"] for s in adapter_seeds])),
                    "pointing_game_acc": float(np.mean([s["pointing_game_acc"] for s in adapter_seeds])),
                }
                plot_similarity_vs_adapter(
                    sim_loc, adapter_avg,
                    figures_dir / f"similarity_vs_adapter.{fmt}",
                )

    # Fig 5: Sample masks (only once, as png — expensive to generate)
    print("\nGenerating sample mask predictions (this trains a quick adapter)...")
    plot_sample_masks(figures_dir / "sample_masks.png", n_samples=6)

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
