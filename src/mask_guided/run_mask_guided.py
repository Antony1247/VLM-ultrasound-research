"""Experiment: Mask-Guided Adapter training and evaluation.

Trains the MaskGuidedAdapter on k-shot BUSI data with GT mask supervision,
then evaluates both classification accuracy and localization quality.

Compares against:
  - CLS linear probe (baseline, no mask info)
  - Vanilla DualAdapter (no mask supervision)
  - MaskGuidedAdapter (classification + localization joint training)

Run:
    python src/mask_guided/run_mask_guided.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.data.masked_dataset import _find_mask_path
from src.models.clip_model import BiomedCLIPZeroShot
from src.models.dual_adapter import DualAdapter
from src.mask_guided.patch_probe import (
    extract_tokens,
    project_to_clip_space,
    train_probe,
    evaluate_probe,
)
from src.mask_guided.mask_guided_adapter import MaskGuidedAdapter


# ---------------------------------------------------------------------------
# Config / device helpers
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


# ---------------------------------------------------------------------------
# Mask helpers
# ---------------------------------------------------------------------------

def load_mask_array(img_path: Path, target_size: int = 224) -> np.ndarray | None:
    mask_path = _find_mask_path(img_path)
    if mask_path is None:
        return None
    mask = Image.open(mask_path).convert("L").resize(
        (target_size, target_size), Image.NEAREST
    )
    return np.array(mask) > 0


def downsample_mask(mask: np.ndarray, grid_size: int = 14) -> np.ndarray:
    """Downsample a (H, W) binary mask to (grid_size, grid_size) via area averaging."""
    mask_pil = Image.fromarray(mask.astype(np.uint8) * 255)
    small = mask_pil.resize((grid_size, grid_size), Image.BILINEAR)
    return (np.array(small, dtype=np.float32) / 255.0) > 0.5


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


# ---------------------------------------------------------------------------
# Feature extraction with patch tokens and masks
# ---------------------------------------------------------------------------

def extract_features_with_masks(
    clip_model: BiomedCLIPZeroShot,
    dataset: BUSIDataset,
    full_ds: BUSIDataset,
    indices: list[int],
    device: torch.device,
    grid_size: int = 14,
) -> dict[str, np.ndarray]:
    """Extract CLS (512), patch tokens (768), labels, and downsampled masks.

    Returns dict with:
      - cls_512:     (N, 512)
      - patch_768:   (N, 196, 768)
      - labels:      (N,)
      - masks_14:    (N, 14, 14) binary float32
      - has_mask:    (N,) bool — whether a GT mask exists
    """
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    all_cls, all_patch, all_labels = [], [], []
    all_masks, all_has_mask = [], []

    sample_idx = 0
    for batch in loader:
        imgs = batch["image"].to(device)
        labels = batch["label"].numpy()
        bsz = imgs.shape[0]

        cls_tok, patch_tok = extract_tokens(clip_model, imgs, device)
        cls_proj = project_to_clip_space(clip_model, cls_tok)

        all_cls.append(F.normalize(cls_proj, dim=-1).cpu().numpy())
        all_patch.append(patch_tok.cpu().numpy())
        all_labels.append(labels)

        # Load GT masks
        for j in range(bsz):
            global_i = indices[sample_idx + j]
            img_path, _ = full_ds._samples[global_i]
            gt = load_mask_array(img_path, target_size=224)
            if gt is not None and gt.any():
                mask_down = downsample_mask(gt, grid_size)
                all_masks.append(mask_down.astype(np.float32))
                all_has_mask.append(True)
            else:
                all_masks.append(np.zeros((grid_size, grid_size), dtype=np.float32))
                all_has_mask.append(False)

        sample_idx += bsz

    return {
        "cls_512": np.concatenate(all_cls),
        "patch_768": np.concatenate(all_patch),
        "labels": np.concatenate(all_labels),
        "masks_14": np.stack(all_masks),
        "has_mask": np.array(all_has_mask),
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_mask_guided_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Mask-Guided Adapter Experiment")
    print("=" * 60)

    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    img_size = config["data"]["image_size"]
    seeds = config["few_shot"]["seeds"][:3]  # Use fewer seeds — training is heavier
    k = 20

    # Load model
    clip_model = BiomedCLIPZeroShot(device=device)

    # Datasets
    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    train_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=test_idx)

    # Text features
    prompts = config["prompts"]["busi"]["clinical"]
    tokens = clip_model.tokenizer(list(prompts.values())).to(device)
    with torch.no_grad():
        text_features = clip_model.model.encode_text(tokens)
        text_features = F.normalize(text_features, dim=-1)
    text_np = text_features.cpu().numpy()

    # Extract features
    print("Extracting training features + masks...")
    train_feats = extract_features_with_masks(
        clip_model, train_ds, full_ds, train_idx, device
    )
    print("Extracting test features + masks...")
    test_feats = extract_features_with_masks(
        clip_model, test_ds, full_ds, test_idx, device
    )

    # Move CLIP to CPU to free memory
    clip_model.model = clip_model.model.to("cpu")
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    results_by_seed = []

    for seed in seeds:
        print(f"\n--- Seed {seed} ---")

        train_labels = train_feats["labels"]
        k_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)

        # Filter to samples with masks for localization training
        k_has_mask = [i for i in k_idx if train_feats["has_mask"][i]]
        print(f"  k-shot: {len(k_idx)} total, {len(k_has_mask)} with masks")

        seed_result = {"seed": seed}

        # ---- 1. CLS linear probe (baseline) ----
        clf = train_probe(
            train_feats["cls_512"][k_idx],
            train_labels[k_idx],
            seed=seed,
        )
        baseline = evaluate_probe(clf, test_feats["cls_512"], test_feats["labels"])
        seed_result["cls_probe"] = baseline
        print(f"  CLS probe accuracy: {baseline['accuracy']:.4f}")

        # ---- 2. Vanilla DualAdapter (no mask) ----
        da = DualAdapter(embed_dim=512, num_classes=3)
        da.fit(
            train_feats["cls_512"][k_idx],
            train_labels[k_idx],
            text_np,
            epochs=100,
            lr=2e-5,
            device=device,
        )
        da_preds = da.predict(test_feats["cls_512"], text_np)
        da_acc = float((da_preds == test_feats["labels"]).mean())
        seed_result["dual_adapter"] = {"accuracy": da_acc}
        print(f"  DualAdapter accuracy: {da_acc:.4f}")
        del da

        # ---- 3. MaskGuidedAdapter (Branch 1+2 independent) ----
        mga = MaskGuidedAdapter(
            embed_dim=512, patch_dim=768, num_classes=3,
        )

        # Use only masked samples for training
        if len(k_has_mask) >= 3:
            history = mga.fit(
                train_feats["cls_512"][k_has_mask],
                train_feats["patch_768"][k_has_mask],
                train_labels[k_has_mask],
                train_feats["masks_14"][k_has_mask],
                text_np,
                epochs=150,
                lr=2e-4,
                lambda_loc=1.0,
                device=device,
                verbose=True,
            )

            # Classification accuracy
            mga_preds = mga.predict(
                test_feats["cls_512"], text_np
            )
            mga_acc = float((mga_preds == test_feats["labels"]).mean())
            seed_result["mask_guided"] = {"accuracy": mga_acc}
            print(f"  MaskGuidedAdapter accuracy: {mga_acc:.4f}")

            # Localization evaluation on test set
            test_has_mask = test_feats["has_mask"]
            if test_has_mask.any():
                mga_preds_all, mga_masks_pred = mga.predict_with_masks(
                    torch.from_numpy(test_feats["cls_512"]),
                    torch.from_numpy(test_feats["patch_768"]),
                    torch.from_numpy(text_np),
                )

                loc_records = []
                for i in range(len(test_feats["labels"])):
                    if not test_has_mask[i]:
                        continue

                    # Upsample predicted mask to image size
                    pred_mask_14 = mga_masks_pred[i]  # (14, 14)
                    pred_pil = Image.fromarray(
                        (pred_mask_14 * 255).astype(np.uint8)
                    ).resize((img_size, img_size), Image.BILINEAR)
                    pred_heatmap = np.array(pred_pil, dtype=np.float32) / 255.0
                    pred_binary = pred_heatmap >= 0.5

                    # GT mask at image size
                    global_i = test_idx[i]
                    img_path, label = full_ds._samples[global_i]
                    gt_mask = load_mask_array(img_path, target_size=img_size)
                    if gt_mask is None or not gt_mask.any():
                        continue

                    loc_records.append({
                        "iou": compute_iou(pred_binary, gt_mask),
                        "dice": compute_dice(pred_binary, gt_mask),
                        "pointing_game": pointing_game(pred_heatmap, gt_mask),
                        "label": int(label),
                    })

                if loc_records:
                    ious = [r["iou"] for r in loc_records]
                    dices = [r["dice"] for r in loc_records]
                    pgs = [r["pointing_game"] for r in loc_records]
                    seed_result["mask_guided"]["localization"] = {
                        "n_images": len(loc_records),
                        "mean_iou": float(np.mean(ious)),
                        "std_iou": float(np.std(ious)),
                        "mean_dice": float(np.mean(dices)),
                        "pointing_game_acc": float(np.mean(pgs)),
                    }
                    loc = seed_result["mask_guided"]["localization"]
                    print(
                        f"  Localization: IoU={loc['mean_iou']:.3f}, "
                        f"Dice={loc['mean_dice']:.3f}, "
                        f"PG={loc['pointing_game_acc']:.3f}"
                    )

            seed_result["mask_guided"]["final_loss"] = history[-1] if history else {}
        else:
            print("  Not enough masked samples — skipping MaskGuidedAdapter")
            seed_result["mask_guided"] = {"skipped": True}

        del mga

        # ---- 4. MaskGuidedAdapter COMBINED (Branch 1+2 connected) ----
        mga_c = MaskGuidedAdapter(
            embed_dim=512, patch_dim=768, num_classes=3,
        )

        if len(k_has_mask) >= 3:
            print("  Training combined adapter (Branch 1+2 connected)...")
            history_c = mga_c.fit(
                train_feats["cls_512"][k_has_mask],
                train_feats["patch_768"][k_has_mask],
                train_labels[k_has_mask],
                train_feats["masks_14"][k_has_mask],
                text_np,
                epochs=150,
                lr=2e-4,
                lambda_loc=1.0,
                combined=True,
                device=device,
                verbose=True,
            )

            # Classification accuracy (combined)
            mga_c_preds = mga_c.predict_combined(
                test_feats["cls_512"],
                test_feats["patch_768"],
                text_np,
            )
            mga_c_acc = float((mga_c_preds == test_feats["labels"]).mean())
            beta_final = float(torch.sigmoid(mga_c._combine_logit).item())
            seed_result["mask_guided_combined"] = {
                "accuracy": mga_c_acc,
                "blend_weight": beta_final,
                "final_loss": history_c[-1] if history_c else {},
            }
            print(
                f"  MaskGuided COMBINED accuracy: {mga_c_acc:.4f}  "
                f"(β={beta_final:.3f}, "
                f"CLS={beta_final:.0%} / mask-pool={1-beta_final:.0%})"
            )

            # Also evaluate CLS-only accuracy from the same combined model
            mga_c_cls_preds = mga_c.predict(test_feats["cls_512"], text_np)
            mga_c_cls_acc = float((mga_c_cls_preds == test_feats["labels"]).mean())
            seed_result["mask_guided_combined"]["cls_only_accuracy"] = mga_c_cls_acc

            # Localization from combined model
            if test_has_mask.any():
                _, mga_c_masks = mga_c.predict_with_masks(
                    torch.from_numpy(test_feats["cls_512"]),
                    torch.from_numpy(test_feats["patch_768"]),
                    torch.from_numpy(text_np),
                    combined=True,
                )

                loc_c_records = []
                for i in range(len(test_feats["labels"])):
                    if not test_has_mask[i]:
                        continue
                    pred_mask_14 = mga_c_masks[i]
                    pred_pil = Image.fromarray(
                        (pred_mask_14 * 255).astype(np.uint8)
                    ).resize((img_size, img_size), Image.BILINEAR)
                    pred_heatmap = np.array(pred_pil, dtype=np.float32) / 255.0
                    pred_binary = pred_heatmap >= 0.5

                    global_i = test_idx[i]
                    img_path, label = full_ds._samples[global_i]
                    gt_mask = load_mask_array(img_path, target_size=img_size)
                    if gt_mask is None or not gt_mask.any():
                        continue

                    loc_c_records.append({
                        "iou": compute_iou(pred_binary, gt_mask),
                        "dice": compute_dice(pred_binary, gt_mask),
                        "pointing_game": pointing_game(pred_heatmap, gt_mask),
                    })

                if loc_c_records:
                    seed_result["mask_guided_combined"]["localization"] = {
                        "n_images": len(loc_c_records),
                        "mean_iou": float(np.mean([r["iou"] for r in loc_c_records])),
                        "mean_dice": float(np.mean([r["dice"] for r in loc_c_records])),
                        "pointing_game_acc": float(np.mean([r["pointing_game"] for r in loc_c_records])),
                    }
                    loc_c = seed_result["mask_guided_combined"]["localization"]
                    print(
                        f"  Combined Localization: IoU={loc_c['mean_iou']:.3f}, "
                        f"Dice={loc_c['mean_dice']:.3f}, "
                        f"PG={loc_c['pointing_game_acc']:.3f}"
                    )
        else:
            seed_result["mask_guided_combined"] = {"skipped": True}

        del mga_c
        results_by_seed.append(seed_result)

    # --- Aggregate across seeds ---
    aggregated = {}
    for model_key in ("cls_probe", "dual_adapter", "mask_guided", "mask_guided_combined"):
        accs = [
            s[model_key]["accuracy"]
            for s in results_by_seed
            if model_key in s and "accuracy" in s.get(model_key, {})
        ]
        if accs:
            aggregated[model_key] = {
                "mean_accuracy": float(np.mean(accs)),
                "std_accuracy": float(np.std(accs)),
            }

    # Aggregate blend weights for combined model
    betas = [
        s["mask_guided_combined"]["blend_weight"]
        for s in results_by_seed
        if "blend_weight" in s.get("mask_guided_combined", {})
    ]
    if betas and "mask_guided_combined" in aggregated:
        aggregated["mask_guided_combined"]["mean_blend_weight"] = float(np.mean(betas))

    # Aggregate localization for both models
    for model_key in ("mask_guided", "mask_guided_combined"):
        loc_ious = [
            s[model_key]["localization"]["mean_iou"]
            for s in results_by_seed
            if "localization" in s.get(model_key, {})
        ]
        if loc_ious:
            aggregated[f"{model_key}_localization"] = {
                "mean_iou": float(np.mean(loc_ious)),
                "std_iou": float(np.std(loc_ious)),
            }

    print("\n=== AGGREGATED ===")
    for key, vals in aggregated.items():
        print(f"  [{key}] {vals}")

    return {"per_seed": results_by_seed, "aggregated": aggregated}


def main():
    config = load_config()
    results = run_mask_guided_experiment(config)

    output_dir = PROJECT_ROOT / "results" / "mask_guided" / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"mask_guided_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
