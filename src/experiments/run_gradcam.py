"""Experiment 5: Grad-CAM localization vs. BUSI segmentation masks.

For each test image we compute a spatial saliency map and compare it to the
ground-truth lesion mask via IoU, Dice, and pointing-game accuracy.

Two models are evaluated:
  - BiomedCLIP + linear probe (k=20): gradient-weighted saliency at the image
    input level (Input × Gradient), because ViT patch grids require only a
    simple spatial reshape.
  - ResNet-50 (ImageNet fine-tuned, k=20): standard Grad-CAM on the last
    convolutional block (layer4).

Grad computations are forced to CPU when the backend does not support
autograd (e.g. MPS on some PyTorch builds).

Run:
    python src/experiments/run_gradcam.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.data.masked_dataset import _find_mask_path
from src.models.clip_model import BiomedCLIPZeroShot
from src.models.resnet_model import ResNetFewShot


# ---------------------------------------------------------------------------
# Config helpers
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
# Mask utilities
# ---------------------------------------------------------------------------

def load_mask_array(img_path: Path, target_size: int = 224) -> np.ndarray | None:
    """Return a binary (H, W) boolean array of the lesion mask, or None."""
    mask_path = _find_mask_path(img_path)
    if mask_path is None:
        return None
    mask = Image.open(mask_path).convert("L").resize(
        (target_size, target_size), Image.NEAREST
    )
    return np.array(mask) > 0


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    intersection = (pred_mask & gt_mask).sum()
    union = (pred_mask | gt_mask).sum()
    return float(intersection / union) if union > 0 else 0.0


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    intersection = (pred_mask & gt_mask).sum()
    total = pred_mask.sum() + gt_mask.sum()
    return float(2 * intersection / total) if total > 0 else 0.0


def pointing_game(heatmap: np.ndarray, gt_mask: np.ndarray) -> bool:
    """True if the peak activation pixel falls within the ground-truth mask."""
    peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
    return bool(gt_mask[peak])


def heatmap_to_binary(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Threshold heatmap at `threshold` × max_value → binary mask."""
    max_val = heatmap.max()
    if max_val < 1e-8:
        return np.zeros_like(heatmap, dtype=bool)
    return heatmap >= threshold * max_val


# ---------------------------------------------------------------------------
# BiomedCLIP saliency (Input × Gradient)
# ---------------------------------------------------------------------------

def biomedclip_saliency(
    clip_model: BiomedCLIPZeroShot,
    clf: LogisticRegression,
    image_tensor: torch.Tensor,
    target_class: int,
    grad_device: torch.device,
) -> np.ndarray:
    """Compute Input × |Gradient| saliency map for BiomedCLIP + linear probe.

    Returns:
        (H, W) float32 heatmap, values in [0, 1].
    """
    clip_model.model.eval()
    image_tensor = image_tensor.unsqueeze(0).to(grad_device).requires_grad_(True)

    # Forward through frozen VLM encoder (without no_grad context)
    clip_model.model = clip_model.model.to(grad_device)
    features = clip_model.model.encode_image(image_tensor)
    features = F.normalize(features, dim=-1)  # (1, D)

    # Forward through linear probe (use numpy weights as tensors)
    coef = torch.from_numpy(clf.coef_.astype(np.float32)).to(grad_device)   # (C, D)
    intercept = torch.from_numpy(clf.intercept_.astype(np.float32)).to(grad_device)  # (C,)
    scores = features @ coef.T + intercept  # (1, C)

    # Backward from target class score
    clip_model.model.zero_grad()
    if image_tensor.grad is not None:
        image_tensor.grad.zero_()
    scores[0, target_class].backward()

    if image_tensor.grad is None:
        return np.zeros((image_tensor.shape[-2], image_tensor.shape[-1]), dtype=np.float32)

    # Input × |gradient| averaged over channels
    grad = image_tensor.grad.detach().cpu()          # (1, C, H, W)
    inp = image_tensor.detach().cpu()                # (1, C, H, W)
    saliency = (inp.abs() * grad.abs()).squeeze(0)   # (C, H, W)
    saliency = saliency.mean(dim=0).numpy()          # (H, W)

    # Normalize to [0, 1]
    mn, mx = saliency.min(), saliency.max()
    if mx > mn:
        saliency = (saliency - mn) / (mx - mn)
    return saliency.astype(np.float32)


# ---------------------------------------------------------------------------
# ResNet Grad-CAM
# ---------------------------------------------------------------------------

class _GradCamHooks:
    """Forward/backward hooks to capture layer4 activations and gradients."""

    def __init__(self, layer):
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd = layer.register_forward_hook(self._fwd_hook)
        self._bwd = layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, _, __, output):
        self.activations = output.detach()

    def _bwd_hook(self, _, __, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()


def resnet_gradcam(
    resnet_model: ResNetFewShot,
    image_tensor: torch.Tensor,
    target_class: int,
    grad_device: torch.device,
    img_size: int = 224,
) -> np.ndarray:
    """Standard Grad-CAM on ResNet-50 layer4.

    Returns:
        (H, W) float32 heatmap, values in [0, 1].
    """
    resnet_model.model = resnet_model.model.to(grad_device)
    resnet_model.model.eval()

    hooks = _GradCamHooks(resnet_model.model.layer4)

    img = image_tensor.unsqueeze(0).to(grad_device).requires_grad_(True)
    logits = resnet_model.model(img)

    resnet_model.model.zero_grad()
    logits[0, target_class].backward()

    hooks.remove()

    if hooks.activations is None or hooks.gradients is None:
        return np.zeros((img_size, img_size), dtype=np.float32)

    acts = hooks.activations.squeeze(0)   # (C, h, w)
    grads = hooks.gradients.squeeze(0)    # (C, h, w)
    weights = grads.mean(dim=(1, 2))      # (C,)
    cam = F.relu((weights[:, None, None] * acts).sum(dim=0))  # (h, w)

    # Upsample to image size
    cam = cam.cpu().numpy()
    cam_pil = Image.fromarray(cam).resize((img_size, img_size), Image.BILINEAR)
    cam = np.array(cam_pil, dtype=np.float32)

    mn, mx = cam.min(), cam.max()
    if mx > mn:
        cam = (cam - mn) / (mx - mn)
    return cam


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def train_probe_and_resnet(config, k=20, seed=0):
    """Train BiomedCLIP probe and ResNet-50 on k-shot data, return both."""
    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()

    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )
    train_labels = [full_ds.labels[i] for i in train_idx]

    # ---- BiomedCLIP probe ----
    clip_model = BiomedCLIPZeroShot(device=device)
    train_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=clip_model.preprocess, indices=test_idx)

    def extract(ds):
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        feats, labs = [], []
        for batch in loader:
            with torch.no_grad():
                f = clip_model.model.encode_image(batch["image"].to(device))
                f = F.normalize(f, dim=-1).detach().cpu().numpy()
            feats.append(f)
            labs.append(batch["label"].numpy())
        return np.concatenate(feats), np.concatenate(labs)

    train_feats, train_labs = extract(train_ds)
    test_feats, test_labs = extract(test_ds)

    k_idx = sample_k_shot(train_labs.tolist(), k=k, seed=seed)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(train_feats[k_idx], train_labs[k_idx])

    # Move CLIP back to CPU to free GPU memory for grad computation
    clip_model.model = clip_model.model.to("cpu")

    # ---- ResNet-50 (ImageNet pretrained, fine-tuned) ----
    from src.data.transforms import get_resnet_transform

    resnet = ResNetFewShot(num_classes=3, pretrained=True, device=device)
    k_global = [train_idx[i] for i in k_idx]
    resnet_train_ds = BUSIDataset(
        busi_root, transform=get_resnet_transform(training=True), indices=k_global
    )
    resnet_test_ds = BUSIDataset(
        busi_root, transform=get_resnet_transform(training=False), indices=test_idx
    )
    resnet_loader = DataLoader(
        resnet_train_ds,
        batch_size=min(32, len(resnet_train_ds)),
        shuffle=True,
        num_workers=0,
    )
    resnet.train_few_shot(resnet_loader, epochs=config["models"]["resnet"]["epochs"],
                          lr=config["models"]["resnet"]["lr"])

    return clip_model, clf, resnet, test_idx, test_labs, test_feats


def run_gradcam_experiment(config: dict) -> dict:
    """Evaluate Grad-CAM / saliency localization on BUSI test set."""
    print("=" * 60)
    print("Experiment 5: Grad-CAM Localization vs. Segmentation Masks")
    print("=" * 60)

    busi_root = Path(config["data"]["busi_root"]).expanduser()
    img_size = config["data"]["image_size"]
    seeds = config["few_shot"]["seeds"]
    k = 20

    # Gradient computation device: fall back to CPU if MPS doesn't support autograd
    grad_device = torch.device("cpu")

    results_by_seed = []

    for seed in seeds:
        print(f"\n-- Seed {seed} --")
        clip_model, clf, resnet, test_idx, test_labels, _ = train_probe_and_resnet(
            config, k=k, seed=seed
        )

        from src.data.transforms import get_resnet_transform
        clip_preprocess = clip_model.preprocess
        resnet_preprocess = get_resnet_transform(training=False)

        per_image = {"biomedclip": [], "resnet": []}
        full_ds = BUSIDataset(busi_root)

        for local_i, global_i in enumerate(test_idx):
            img_path, label = full_ds._samples[global_i]
            gt_mask = load_mask_array(img_path, target_size=img_size)
            if gt_mask is None or not gt_mask.any():
                continue  # Skip images without annotated lesions

            # ---- BiomedCLIP saliency ----
            raw_img = Image.open(img_path).convert("RGB")
            clip_tensor = clip_preprocess(raw_img)
            pred_class = int(
                (torch.from_numpy(clf.coef_.astype(np.float32))
                 @ torch.from_numpy(
                     F.normalize(
                         clip_model.model.encode_image(
                             clip_tensor.unsqueeze(0)
                         ).detach(), dim=-1
                     ).squeeze().numpy()
                 ).float()
                 + torch.from_numpy(clf.intercept_.astype(np.float32))
                ).argmax().item()
            )

            saliency = biomedclip_saliency(
                clip_model, clf, clip_tensor, pred_class, grad_device
            )
            # Resize saliency to match gt_mask
            sal_pil = Image.fromarray((saliency * 255).astype(np.uint8)).resize(
                (img_size, img_size), Image.BILINEAR
            )
            saliency_resized = np.array(sal_pil, dtype=np.float32) / 255.0
            bin_mask = heatmap_to_binary(saliency_resized, threshold=0.5)

            per_image["biomedclip"].append({
                "iou": compute_iou(bin_mask, gt_mask),
                "dice": compute_dice(bin_mask, gt_mask),
                "pointing_game": pointing_game(saliency_resized, gt_mask),
                "correct": pred_class == label,
                "label": int(label),
            })

            # ---- ResNet Grad-CAM ----
            resnet_tensor = resnet_preprocess(raw_img)
            cam = resnet_gradcam(resnet, resnet_tensor, pred_class, grad_device, img_size)
            bin_cam = heatmap_to_binary(cam, threshold=0.5)

            per_image["resnet"].append({
                "iou": compute_iou(bin_cam, gt_mask),
                "dice": compute_dice(bin_cam, gt_mask),
                "pointing_game": pointing_game(cam, gt_mask),
                "correct": pred_class == label,
                "label": int(label),
            })

        # Aggregate per seed
        seed_result = {"seed": seed}
        for model_name, records in per_image.items():
            if not records:
                continue
            ious = [r["iou"] for r in records]
            dices = [r["dice"] for r in records]
            pg = [r["pointing_game"] for r in records]
            correct_ious = [r["iou"] for r in records if r["correct"]]
            incorrect_ious = [r["iou"] for r in records if not r["correct"]]

            # Per-class breakdown
            class_ious: dict[str, list] = {cn: [] for cn in BUSIDataset.CLASS_NAMES}
            for r in records:
                class_ious[BUSIDataset.CLASS_NAMES[r["label"]]].append(r["iou"])

            seed_result[model_name] = {
                "n_images": len(records),
                "mean_iou": float(np.mean(ious)),
                "mean_dice": float(np.mean(dices)),
                "pointing_game_acc": float(np.mean(pg)),
                "correct_iou": float(np.mean(correct_ious)) if correct_ious else None,
                "incorrect_iou": float(np.mean(incorrect_ious)) if incorrect_ious else None,
                "per_class_iou": {
                    cls: float(np.mean(v)) if v else None
                    for cls, v in class_ious.items()
                },
            }
            print(
                f"  [{model_name}] IoU={seed_result[model_name]['mean_iou']:.3f}, "
                f"Dice={seed_result[model_name]['mean_dice']:.3f}, "
                f"PG={seed_result[model_name]['pointing_game_acc']:.3f}"
            )

        results_by_seed.append(seed_result)

        # Free memory between seeds
        del clip_model, clf, resnet

    # Aggregate across seeds
    aggregated = {}
    for model_name in ("biomedclip", "resnet"):
        model_seeds = [s[model_name] for s in results_by_seed if model_name in s]
        if not model_seeds:
            continue
        aggregated[model_name] = {
            "mean_iou": float(np.mean([s["mean_iou"] for s in model_seeds])),
            "std_iou": float(np.std([s["mean_iou"] for s in model_seeds])),
            "mean_dice": float(np.mean([s["mean_dice"] for s in model_seeds])),
            "pointing_game_acc": float(np.mean([s["pointing_game_acc"] for s in model_seeds])),
            "correct_iou": float(np.mean(
                [s["correct_iou"] for s in model_seeds if s["correct_iou"] is not None]
            )) if any(s["correct_iou"] is not None for s in model_seeds) else None,
            "incorrect_iou": float(np.mean(
                [s["incorrect_iou"] for s in model_seeds if s["incorrect_iou"] is not None]
            )) if any(s["incorrect_iou"] is not None for s in model_seeds) else None,
        }

    print("\n=== AGGREGATED RESULTS ===")
    for model_name, agg in aggregated.items():
        print(f"[{model_name}] IoU={agg['mean_iou']:.3f}±{agg['std_iou']:.3f}, "
              f"Dice={agg['mean_dice']:.3f}, PG={agg['pointing_game_acc']:.3f}")
        if agg["correct_iou"] is not None:
            print(f"  Correct preds IoU: {agg['correct_iou']:.3f} | "
                  f"Incorrect preds IoU: {agg['incorrect_iou']:.3f}")

    return {"per_seed": results_by_seed, "aggregated": aggregated}


def main():
    config = load_config()
    results = run_gradcam_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_5"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"gradcam_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()