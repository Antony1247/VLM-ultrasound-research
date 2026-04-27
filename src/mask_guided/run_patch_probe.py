"""Experiment: Patch-level linear probing and patch-text similarity evaluation.

Compares four linear probes on BiomedCLIP features:
  1. CLS token (768-dim, raw ViT space)
  2. CLS token (512-dim, CLIP projected space)
  3. Pooled patch tokens (768-dim)
  4. Pooled patch tokens (512-dim, projected)

Additionally evaluates patch-text similarity heatmaps against GT masks
(IoU, Dice, pointing-game) — a gradient-free alternative to GradCAM.

Run:
    python src/mask_guided/run_patch_probe.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.data.masked_dataset import _find_mask_path
from src.models.clip_model import BiomedCLIPZeroShot
from src.mask_guided.patch_probe import (
    extract_dataset_features,
    extract_tokens,
    patch_text_similarity,
    project_to_clip_space,
    similarity_to_heatmap,
    train_probe,
    evaluate_probe,
)


# ---------------------------------------------------------------------------
# Helpers (shared with run_gradcam.py)
# ---------------------------------------------------------------------------

def load_config(path=None):
    if path is None:
        path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_mask_array(img_path: Path, target_size: int = 224) -> np.ndarray | None:
    mask_path = _find_mask_path(img_path)
    if mask_path is None:
        return None
    mask = Image.open(mask_path).convert("L").resize(
        (target_size, target_size), Image.NEAREST
    )
    return np.array(mask) > 0


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(inter / union) if union > 0 else 0.0


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = (pred & gt).sum()
    total = pred.sum() + gt.sum()
    return float(2 * inter / total) if total > 0 else 0.0


def pointing_game(heatmap: np.ndarray, gt: np.ndarray) -> bool:
    peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
    return bool(gt[peak])


def heatmap_to_binary(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    mx = heatmap.max()
    if mx < 1e-8:
        return np.zeros_like(heatmap, dtype=bool)
    return heatmap >= threshold * mx


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_patch_probe_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Patch Probe Experiment: CLS vs Patch tokens + Patch-Text Similarity")
    print("=" * 60)

    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    img_size = config["data"]["image_size"]
    seeds = config["few_shot"]["seeds"]
    k_values = config["few_shot"]["k_values"]

    # Load model once
    clip_model = BiomedCLIPZeroShot(device=device)

    # Build datasets
    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    train_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=test_idx)

    # Extract features once
    print("Extracting training features...")
    train_feats = extract_dataset_features(clip_model, train_ds, device=device)
    print("Extracting test features...")
    test_feats = extract_dataset_features(clip_model, test_ds, device=device)

    # Encode text prompts for similarity maps
    prompt_key = "clinical"
    prompts = config["prompts"]["busi"][prompt_key]
    class_names = list(prompts.keys())
    tokens = clip_model.tokenizer(list(prompts.values())).to(device)
    with torch.no_grad():
        text_features = clip_model.model.encode_text(tokens)
        text_features = F.normalize(text_features, dim=-1)  # (C, 512)

    # --- Probe evaluation ---
    probe_names = {
        "cls_768": "CLS (768, ViT space)",
        "cls_512": "CLS (512, CLIP space)",
        "patch_pooled": "Patch pooled (768)",
        "patch_proj_pooled": "Patch pooled (512, projected)",
    }

    all_results = {"probes": {}, "similarity_localization": {}}

    for k in k_values:
        print(f"\n--- k = {k} ---")
        probe_results = {name: [] for name in probe_names}

        for seed in seeds:
            train_labels = train_feats["labels"]
            k_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)

            for feat_key, display_name in probe_names.items():
                clf = train_probe(
                    train_feats[feat_key][k_idx],
                    train_labels[k_idx],
                    seed=seed,
                )
                result = evaluate_probe(clf, test_feats[feat_key], test_feats["labels"])
                probe_results[feat_key].append(result["accuracy"])

        for feat_key, display_name in probe_names.items():
            accs = probe_results[feat_key]
            mean_acc = float(np.mean(accs))
            std_acc = float(np.std(accs))
            all_results["probes"].setdefault(feat_key, {})[k] = {
                "mean": mean_acc,
                "std": std_acc,
            }
            print(f"  {display_name}: {mean_acc:.4f} +/- {std_acc:.4f}")

    # --- Patch-text similarity localization ---
    print("\n--- Patch-Text Similarity Localization (vs GT masks) ---")

    full_ds_raw = BUSIDataset(busi_root)
    test_ds_preproc = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=test_idx)

    loc_records = []

    for local_i in range(len(test_ds_preproc)):
        global_i = test_idx[local_i]
        img_path, label = full_ds_raw._samples[global_i]
        gt_mask = load_mask_array(img_path, target_size=img_size)
        if gt_mask is None or not gt_mask.any():
            continue

        sample = test_ds_preproc[local_i]
        img_tensor = sample["image"].unsqueeze(0).to(device)

        cls_tok, patch_tok = extract_tokens(clip_model, img_tensor, device)
        patch_proj = project_to_clip_space(clip_model, patch_tok)  # (1, 196, 512)
        patch_proj_norm = F.normalize(patch_proj, dim=-1)

        sim_map = patch_text_similarity(patch_proj_norm, text_features)  # (1, C, 14, 14)

        # Use the GT label's similarity channel
        heatmap = similarity_to_heatmap(sim_map, class_idx=label, target_size=img_size)
        bin_mask = heatmap_to_binary(heatmap, threshold=0.5)

        loc_records.append({
            "iou": compute_iou(bin_mask, gt_mask),
            "dice": compute_dice(bin_mask, gt_mask),
            "pointing_game": pointing_game(heatmap, gt_mask),
            "label": int(label),
        })

    if loc_records:
        ious = [r["iou"] for r in loc_records]
        dices = [r["dice"] for r in loc_records]
        pgs = [r["pointing_game"] for r in loc_records]

        all_results["similarity_localization"] = {
            "n_images": len(loc_records),
            "mean_iou": float(np.mean(ious)),
            "std_iou": float(np.std(ious)),
            "mean_dice": float(np.mean(dices)),
            "pointing_game_acc": float(np.mean(pgs)),
        }

        # Per-class
        for c, cname in enumerate(BUSIDataset.CLASS_NAMES):
            c_ious = [r["iou"] for r in loc_records if r["label"] == c]
            if c_ious:
                all_results["similarity_localization"][f"iou_{cname}"] = float(np.mean(c_ious))

        sim_loc = all_results["similarity_localization"]
        print(f"  N={sim_loc['n_images']}")
        print(f"  IoU={sim_loc['mean_iou']:.3f} +/- {sim_loc['std_iou']:.3f}")
        print(f"  Dice={sim_loc['mean_dice']:.3f}")
        print(f"  Pointing Game={sim_loc['pointing_game_acc']:.3f}")

    return all_results


def main():
    config = load_config()
    results = run_patch_probe_experiment(config)

    output_dir = PROJECT_ROOT / "results" / "mask_guided" / "patch_probe"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"patch_probe_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
