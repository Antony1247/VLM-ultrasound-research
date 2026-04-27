"""Patch-level feature extraction and linear probing for BiomedCLIP.

BiomedCLIP uses a ViT-B/16 backbone (224px input) producing:
  - 1 CLS token  (768-dim, projected to 512 for CLIP space)
  - 196 patch tokens (14x14 grid, 768-dim each)

This module exposes helpers to:
  1. Extract CLS and patch tokens from the frozen ViT trunk.
  2. Project patch tokens into CLIP's 512-dim space (shared with text).
  3. Compute patch-text similarity maps (14x14 heatmaps per class).
  4. Train linear probes on CLS tokens, pooled patch tokens, or both.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------------
# Token extraction
# ---------------------------------------------------------------------------

def extract_tokens(
    clip_model,
    image_tensor: torch.Tensor,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract CLS and patch tokens from the frozen BiomedCLIP trunk.

    Args:
        clip_model: A BiomedCLIPZeroShot instance (from src.models.clip_model).
        image_tensor: (N, 3, 224, 224) batch of preprocessed images.
        device: Device override. Defaults to the model's current device.

    Returns:
        cls_tokens:   (N, 768) CLS token per image.
        patch_tokens: (N, 196, 768) patch tokens per image.
    """
    if device is None:
        device = next(clip_model.model.parameters()).device
    image_tensor = image_tensor.to(device)

    trunk = clip_model.model.visual.trunk
    with torch.no_grad():
        all_tokens = trunk.forward_features(image_tensor)  # (N, 197, 768)

    cls_tokens = all_tokens[:, 0, :]    # (N, 768)
    patch_tokens = all_tokens[:, 1:, :]  # (N, 196, 768)
    return cls_tokens, patch_tokens


def project_to_clip_space(
    clip_model,
    tokens: torch.Tensor,
) -> torch.Tensor:
    """Project tokens through BiomedCLIP's visual head (768 -> 512).

    Args:
        clip_model: A BiomedCLIPZeroShot instance.
        tokens: (..., 768) tensor of ViT tokens.

    Returns:
        (..., 512) tensor in CLIP's shared embedding space.
    """
    head = clip_model.model.visual.head
    orig_shape = tokens.shape[:-1]
    flat = tokens.reshape(-1, tokens.shape[-1])
    with torch.no_grad():
        projected = head(flat)
    return projected.reshape(*orig_shape, -1)


# ---------------------------------------------------------------------------
# Patch-text similarity maps
# ---------------------------------------------------------------------------

def patch_text_similarity(
    patch_tokens_proj: torch.Tensor,
    text_features: torch.Tensor,
    grid_size: int = 14,
) -> torch.Tensor:
    """Compute per-patch cosine similarity with text embeddings.

    Args:
        patch_tokens_proj: (N, 196, 512) L2-normalised projected patch tokens.
        text_features:     (C, 512) L2-normalised text embeddings.
        grid_size:         Spatial grid side length (14 for ViT-B/16 @ 224).

    Returns:
        (N, C, grid_size, grid_size) similarity maps.
    """
    # Normalise just in case
    p = F.normalize(patch_tokens_proj, dim=-1)   # (N, 196, 512)
    t = F.normalize(text_features, dim=-1)        # (C, 512)

    sim = torch.einsum("npd, cd -> ncp", p, t)   # (N, C, 196)
    return sim.reshape(-1, t.shape[0], grid_size, grid_size)


def similarity_to_heatmap(
    sim_map: torch.Tensor,
    class_idx: int,
    target_size: int = 224,
) -> np.ndarray:
    """Upsample a single class's similarity map to image resolution.

    Args:
        sim_map: (1, C, H, W) or (C, H, W) similarity tensor.
        class_idx: Which class channel to extract.
        target_size: Output spatial size.

    Returns:
        (target_size, target_size) float32 heatmap normalised to [0, 1].
    """
    if sim_map.dim() == 3:
        sim_map = sim_map.unsqueeze(0)
    single = sim_map[:, class_idx: class_idx + 1, :, :]  # (1, 1, H, W)
    up = F.interpolate(single, size=target_size, mode="bilinear", align_corners=False)
    heatmap = up.squeeze().cpu().numpy()
    mn, mx = heatmap.min(), heatmap.max()
    if mx > mn:
        heatmap = (heatmap - mn) / (mx - mn)
    return heatmap.astype(np.float32)


# ---------------------------------------------------------------------------
# Feature extraction for dataset
# ---------------------------------------------------------------------------

def extract_dataset_features(
    clip_model,
    dataset,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Extract CLS, pooled-patch, and projected-CLS features for a full dataset.

    Returns:
        Dictionary with keys:
          - "cls_768":       (N, 768)  raw CLS tokens
          - "cls_512":       (N, 512)  CLS projected to CLIP space
          - "patch_pooled":  (N, 768)  mean-pooled patch tokens
          - "patch_proj_pooled": (N, 512) mean-pooled projected patch tokens
          - "labels":        (N,) int labels
    """
    from torch.utils.data import DataLoader

    if device is None:
        device = next(clip_model.model.parameters()).device

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_cls_768, all_cls_512 = [], []
    all_patch_pooled, all_patch_proj_pooled = [], []
    all_labels = []

    for batch in loader:
        imgs = batch["image"].to(device)
        labels = batch["label"]

        cls_tok, patch_tok = extract_tokens(clip_model, imgs, device)

        # CLS in both spaces
        cls_proj = project_to_clip_space(clip_model, cls_tok)
        all_cls_768.append(F.normalize(cls_tok, dim=-1).cpu().numpy())
        all_cls_512.append(F.normalize(cls_proj, dim=-1).cpu().numpy())

        # Pooled patch tokens
        patch_pooled = patch_tok.mean(dim=1)  # (N, 768)
        patch_proj = project_to_clip_space(clip_model, patch_tok)  # (N, 196, 512)
        patch_proj_pooled = patch_proj.mean(dim=1)  # (N, 512)

        all_patch_pooled.append(F.normalize(patch_pooled, dim=-1).cpu().numpy())
        all_patch_proj_pooled.append(F.normalize(patch_proj_pooled, dim=-1).cpu().numpy())
        all_labels.append(labels.numpy())

    return {
        "cls_768": np.concatenate(all_cls_768),
        "cls_512": np.concatenate(all_cls_512),
        "patch_pooled": np.concatenate(all_patch_pooled),
        "patch_proj_pooled": np.concatenate(all_patch_proj_pooled),
        "labels": np.concatenate(all_labels),
    }


# ---------------------------------------------------------------------------
# Linear probes
# ---------------------------------------------------------------------------

def train_probe(
    features: np.ndarray,
    labels: np.ndarray,
    C: float = 1.0,
    max_iter: int = 1000,
    seed: int = 0,
) -> LogisticRegression:
    """Fit a logistic regression probe on pre-extracted features."""
    clf = LogisticRegression(max_iter=max_iter, C=C, random_state=seed)
    clf.fit(features, labels)
    return clf


def evaluate_probe(
    clf: LogisticRegression,
    features: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute accuracy and per-class accuracy for a fitted probe."""
    preds = clf.predict(features)
    acc = float((preds == labels).mean())

    per_class = {}
    for c in np.unique(labels):
        mask = labels == c
        per_class[int(c)] = float((preds[mask] == labels[mask]).mean())

    return {"accuracy": acc, "per_class_accuracy": per_class}
