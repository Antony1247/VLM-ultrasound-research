"""Mask-Guided Dual Adapter for BiomedCLIP.

Extends the DualAdapter (src/models/dual_adapter.py) with a spatial mask
supervision head.  The frozen ViT patch tokens (14x14 grid) are used to
produce a predicted lesion heatmap that is supervised by the ground-truth
segmentation mask.

Training objective (multi-task):
    L = L_cls + lambda_loc * L_loc  [+ lambda_gc * L_gradcam]

Where:
    L_cls:  Cross-entropy on class prediction (via adapted text weights).
    L_loc:  BCE between predicted spatial attention (from patch-text similarity
            or a learned spatial head) and the downsampled GT mask (14x14).
    L_gradcam (optional): MSE between a GradCAM-derived heatmap and the GT
            mask, acting as a consistency regulariser.

Only the adapter parameters (M, R) and a lightweight spatial head are trained;
the VLM encoders remain frozen.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionHead(nn.Module):
    """Lightweight head that maps patch tokens to a binary mask prediction.

    Takes (N, 196, D) patch features and outputs (N, 1, 14, 14) logits
    that can be supervised against a downsampled GT mask.
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patch_tokens: torch.Tensor, grid_size: int = 14) -> torch.Tensor:
        """
        Args:
            patch_tokens: (N, 196, D)
            grid_size: spatial grid side (14 for ViT-B/16 @ 224).

        Returns:
            (N, 1, grid_size, grid_size) logits (pre-sigmoid).
        """
        logits = self.net(patch_tokens)  # (N, 196, 1)
        return logits.permute(0, 2, 1).reshape(-1, 1, grid_size, grid_size)


class PatchProjector(nn.Module):
    """Projects mask-weighted pooled patch tokens (768) to CLIP space (512).

    This is a learned projection (not the frozen CLIP head) so that the
    combined branch can be trained end-to-end with the adapter.
    """

    def __init__(self, patch_dim: int = 768, embed_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(patch_dim, embed_dim, bias=False)
        # Initialize close to identity-like (truncated SVD-style)
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MaskGuidedAdapter(nn.Module):
    """DualAdapter with mask-guided spatial supervision.

    Trainable parameters:
        - M (D x D): prior-dependent transform (identity init).
        - R (C x D): per-class residual (zero init).
        - spatial_head: lightweight MLP mapping patch tokens to mask logits.
        - patch_proj: projects mask-weighted pooled patches to CLIP space.
        - combine_weight: learned scalar blending CLS and mask-pooled features.

    Everything else (BiomedCLIP image/text encoders) is frozen externally.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        patch_dim: int = 768,
        num_classes: int = 3,
        alpha: float = 0.2,
        temperature: float = 0.07,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_dim = patch_dim
        self.num_classes = num_classes
        self.alpha = alpha
        self.temperature = temperature

        # --- Classification branch (DualAdapter) ---
        self.M = nn.Parameter(torch.eye(embed_dim))
        self.R = nn.Parameter(torch.zeros(num_classes, embed_dim))

        # --- Localization branch ---
        self.spatial_head = SpatialAttentionHead(patch_dim, hidden_dim)

        # --- Combined branch ---
        self.patch_proj = PatchProjector(patch_dim, embed_dim)
        # Learned blend weight (sigmoid → 0-1), init at 0 → sigmoid(0)=0.5
        self._combine_logit = nn.Parameter(torch.tensor(0.0))

    def adjusted_weights(self, text_features: torch.Tensor) -> torch.Tensor:
        """(C, D) adjusted and L2-normalised classifier weights."""
        z_a = text_features @ self.M.T + self.alpha * self.R
        return F.normalize(z_a, dim=-1)

    def classify(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return (N, C) class logits (not softmax)."""
        z_a = self.adjusted_weights(text_features)
        return image_features @ z_a.T / self.temperature

    def predict_mask(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Return (N, 1, 14, 14) mask logits from patch tokens."""
        return self.spatial_head(patch_tokens)

    def mask_weighted_pool(
        self,
        patch_tokens: torch.Tensor,
        mask_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Pool patch tokens weighted by predicted mask attention.

        Args:
            patch_tokens: (N, 196, 768) raw patch tokens.
            mask_logits:  (N, 1, 14, 14) mask logits from spatial_head.

        Returns:
            (N, 512) mask-weighted pooled embedding in CLIP space.
        """
        # Convert logits to weights via sigmoid
        weights = torch.sigmoid(mask_logits)            # (N, 1, 14, 14)
        weights = weights.reshape(weights.shape[0], -1) # (N, 196)

        # Normalise so weights sum to 1 per image
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        # Weighted average of patch tokens
        pooled = torch.einsum("np, npd -> nd", weights, patch_tokens)  # (N, 768)

        # Project to CLIP space
        pooled_proj = self.patch_proj(pooled)            # (N, 512)
        return F.normalize(pooled_proj, dim=-1)

    def classify_combined(
        self,
        image_features: torch.Tensor,
        patch_tokens: torch.Tensor,
        text_features: torch.Tensor,
        mask_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Classify using blended CLS + mask-weighted pooled features.

        The blend weight is learned (sigmoid of a scalar parameter).
        At init, combine_weight = sigmoid(0) = 0.5 (equal blend).

        Args:
            image_features: (N, 512) CLS embeddings.
            patch_tokens:   (N, 196, 768) raw patch tokens.
            text_features:  (C, 512) text embeddings.
            mask_logits:    (N, 1, 14, 14) mask logits.

        Returns:
            (N, C) class logits.
        """
        # Mask-weighted pooled features
        pooled = self.mask_weighted_pool(patch_tokens, mask_logits)  # (N, 512)

        # Learned blend: β * CLS + (1-β) * mask_pooled
        beta = torch.sigmoid(self._combine_logit)
        combined = F.normalize(
            beta * image_features + (1 - beta) * pooled,
            dim=-1,
        )

        z_a = self.adjusted_weights(text_features)
        return combined @ z_a.T / self.temperature

    def forward(
        self,
        image_features: torch.Tensor,
        patch_tokens: torch.Tensor,
        text_features: torch.Tensor,
        combined: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass.

        Args:
            image_features: (N, 512) L2-norm CLS embeddings in CLIP space.
            patch_tokens:   (N, 196, 768) raw patch tokens from ViT trunk.
            text_features:  (C, 512) L2-norm text embeddings.
            combined:       If True, use blended CLS + mask-pooled for
                            classification instead of CLS alone.

        Returns:
            cls_logits:  (N, C)
            mask_logits: (N, 1, 14, 14)
        """
        mask_logits = self.predict_mask(patch_tokens)

        if combined:
            cls_logits = self.classify_combined(
                image_features, patch_tokens, text_features, mask_logits
            )
        else:
            cls_logits = self.classify(image_features, text_features)

        return cls_logits, mask_logits

    def compute_loss(
        self,
        cls_logits: torch.Tensor,
        mask_logits: torch.Tensor,
        labels: torch.Tensor,
        gt_masks: torch.Tensor,
        lambda_loc: float = 1.0,
        gradcam_heatmaps: torch.Tensor | None = None,
        lambda_gc: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Compute the multi-task loss.

        Args:
            cls_logits:  (N, C) classification logits.
            mask_logits: (N, 1, 14, 14) predicted mask logits.
            labels:      (N,) ground-truth class indices.
            gt_masks:    (N, 1, 14, 14) binary GT masks (downsampled).
            lambda_loc:  Weight for the localization loss.
            gradcam_heatmaps: (N, 1, 14, 14) optional GradCAM maps for
                              consistency regularisation.
            lambda_gc:   Weight for the GradCAM consistency loss.

        Returns:
            Dict with "total", "cls", "loc", and optionally "gradcam" losses.
        """
        loss_cls = F.cross_entropy(cls_logits, labels)
        loss_loc = F.binary_cross_entropy_with_logits(mask_logits, gt_masks.float())

        total = loss_cls + lambda_loc * loss_loc
        result = {"total": total, "cls": loss_cls, "loc": loss_loc}

        if gradcam_heatmaps is not None:
            pred_mask_prob = torch.sigmoid(mask_logits)
            loss_gc = F.mse_loss(pred_mask_prob, gradcam_heatmaps)
            total = total + lambda_gc * loss_gc
            result["gradcam"] = loss_gc
            result["total"] = total

        return result

    def fit(
        self,
        train_cls_features: np.ndarray | torch.Tensor,
        train_patch_tokens: np.ndarray | torch.Tensor,
        train_labels: np.ndarray | torch.Tensor,
        train_gt_masks: np.ndarray | torch.Tensor,
        text_features: np.ndarray | torch.Tensor,
        epochs: int = 100,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        lambda_loc: float = 1.0,
        combined: bool = False,
        device: torch.device | None = None,
        verbose: bool = False,
    ) -> list[dict[str, float]]:
        """Train the adapter on k-shot data with mask supervision.

        Args:
            train_cls_features: (N, 512) CLS embeddings in CLIP space.
            train_patch_tokens: (N, 196, 768) raw patch tokens.
            train_labels:       (N,) class labels.
            train_gt_masks:     (N, 14, 14) or (N, 1, 14, 14) binary masks.
            text_features:      (C, 512) text embeddings.
            epochs:  Training epochs.
            lr:      Learning rate.
            weight_decay: L2 regularisation.
            lambda_loc:   Localization loss weight.
            combined:     If True, use blended CLS + mask-pooled features
                          for classification (trains patch_proj and blend weight).
            device:  Target device.
            verbose: Print per-epoch losses.

        Returns:
            List of per-epoch loss dicts.
        """
        if device is None:
            device = next(self.parameters()).device

        def _to_tensor(x, dtype=torch.float32):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x.astype(
                    np.float32 if dtype == torch.float32 else np.int64
                ))
            return x

        img = _to_tensor(train_cls_features).to(device)
        patches = _to_tensor(train_patch_tokens).to(device)
        lbl = _to_tensor(train_labels, torch.int64).to(device)
        masks = _to_tensor(train_gt_masks).to(device)
        txt = _to_tensor(text_features).to(device)

        # Ensure masks are (N, 1, 14, 14)
        if masks.dim() == 3:
            masks = masks.unsqueeze(1)

        self.to(device)
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        history = []
        self.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            cls_logits, mask_logits = self.forward(
                img, patches, txt, combined=combined,
            )
            losses = self.compute_loss(
                cls_logits, mask_logits, lbl, masks, lambda_loc=lambda_loc
            )
            losses["total"].backward()
            optimizer.step()
            scheduler.step()

            record = {k: float(v.item()) for k, v in losses.items()}
            if combined:
                record["blend_weight"] = float(
                    torch.sigmoid(self._combine_logit).item()
                )
            history.append(record)

            if verbose and (epoch + 1) % 20 == 0:
                msg = (
                    f"  epoch {epoch+1}/{epochs}  "
                    f"total={record['total']:.4f}  "
                    f"cls={record['cls']:.4f}  "
                    f"loc={record['loc']:.4f}"
                )
                if combined:
                    msg += f"  β={record['blend_weight']:.3f}"
                print(msg)

        self.eval()
        return history

    @torch.no_grad()
    def predict(
        self,
        image_features: np.ndarray | torch.Tensor,
        text_features: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Return (N,) predicted class indices (CLS-only branch)."""
        if isinstance(image_features, np.ndarray):
            image_features = torch.from_numpy(image_features.astype(np.float32))
        if isinstance(text_features, np.ndarray):
            text_features = torch.from_numpy(text_features.astype(np.float32))
        device = next(self.parameters()).device
        logits = self.classify(image_features.to(device), text_features.to(device))
        return logits.argmax(dim=-1).cpu().numpy()

    @torch.no_grad()
    def predict_combined(
        self,
        image_features: np.ndarray | torch.Tensor,
        patch_tokens: np.ndarray | torch.Tensor,
        text_features: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Return (N,) predicted class indices using combined branch."""
        if isinstance(image_features, np.ndarray):
            image_features = torch.from_numpy(image_features.astype(np.float32))
        if isinstance(patch_tokens, np.ndarray):
            patch_tokens = torch.from_numpy(patch_tokens.astype(np.float32))
        if isinstance(text_features, np.ndarray):
            text_features = torch.from_numpy(text_features.astype(np.float32))
        device = next(self.parameters()).device
        cls_logits, _ = self.forward(
            image_features.to(device),
            patch_tokens.to(device),
            text_features.to(device),
            combined=True,
        )
        return cls_logits.argmax(dim=-1).cpu().numpy()

    @torch.no_grad()
    def predict_with_masks(
        self,
        image_features: torch.Tensor,
        patch_tokens: torch.Tensor,
        text_features: torch.Tensor,
        combined: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted classes and mask probabilities.

        Args:
            combined: If True, classify using blended CLS + mask-pooled.

        Returns:
            preds: (N,) class indices.
            mask_probs: (N, 14, 14) float32 in [0, 1].
        """
        device = next(self.parameters()).device
        cls_logits, mask_logits = self.forward(
            image_features.to(device),
            patch_tokens.to(device),
            text_features.to(device),
            combined=combined,
        )
        preds = cls_logits.argmax(dim=-1).cpu().numpy()
        mask_probs = torch.sigmoid(mask_logits).squeeze(1).cpu().numpy()
        return preds, mask_probs
