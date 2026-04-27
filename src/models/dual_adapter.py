"""DATViL-style Dual Adapter for frozen VLM features.

Architecture (DATViL §3.3):
    Two lightweight trainable parameter sets on top of frozen text/image features:

        M  ∈ ℝ^{D×D}  — prior-dependent transformer (initialized as identity)
        R_c ∈ ℝ^D     — per-class prior-independent residual (initialized as zero)

    Adjusted classifier weight for class c:
        z_c^a = M @ z_c + α * R_c                   (eq. 3)

    Classification probability:
        p(c|x) ∝ exp(cos(I(x), z_c^a) / τ)          (eq. 4)

    Both M and R are learned jointly via cross-entropy on k-shot image embeddings
    while keeping the VLM image and text encoders frozen.

Context-Aware Extension (DATViL §3.4):
    After the dual-adapter is tuned, each test image's top-2 candidate classes
    are identified.  A second set of adapters M', R' (same architecture) is
    trained on discriminative descriptions for only those two candidates,
    and the final decision is a weighted combination:

        z_c'^a = (M z_c + α R_c) + β (M' z_c' + α' R_c')
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualAdapter(nn.Module):
    """Dual residual-style adapter for VLM classifier weights.

    Args:
        embed_dim: Dimension of the VLM image / text embeddings (D).
        num_classes: Number of output classes (C).
        alpha: Residual scale for R (prior-independent component).
        temperature: Logit temperature τ (default 1 / CLIP logit_scale ≈ 0.07).
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        alpha: float = 0.2,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.alpha = alpha
        self.temperature = temperature

        # M: prior-dependent transformer (identity init)
        self.M = nn.Parameter(torch.eye(embed_dim))

        # R: per-class prior-independent residuals (zero init)
        self.R = nn.Parameter(torch.zeros(num_classes, embed_dim))

    def adjusted_weights(
        self, text_features: torch.Tensor
    ) -> torch.Tensor:
        """Compute adjusted classifier weight matrix.

        Args:
            text_features: (C, D) L2-normalized per-class text embeddings.

        Returns:
            (C, D) adjusted and L2-normalized classifier weights z_c^a.
        """
        z_a = text_features @ self.M.T + self.alpha * self.R   # (C, D)
        return F.normalize(z_a, dim=-1)

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return class probabilities.

        Args:
            image_features: (N, D) L2-normalized image embeddings.
            text_features: (C, D) L2-normalized text embeddings.

        Returns:
            (N, C) class probabilities.
        """
        z_a = self.adjusted_weights(text_features)             # (C, D)
        logits = image_features @ z_a.T / self.temperature    # (N, C)
        return F.softmax(logits, dim=-1)

    def fit(
        self,
        train_image_features: np.ndarray | torch.Tensor,
        train_labels: np.ndarray | torch.Tensor,
        text_features: np.ndarray | torch.Tensor,
        epochs: int = 100,
        lr: float = 2e-5,
        weight_decay: float = 1e-4,
        device: torch.device | None = None,
        verbose: bool = False,
    ) -> list[float]:
        """Train M and R on k-shot image embeddings.

        Args:
            train_image_features: (N, D) float32 image embeddings.
            train_labels: (N,) integer class labels.
            text_features: (C, D) float32 text embeddings (frozen).
            epochs: Training epochs.
            lr: Learning rate.
            weight_decay: L2 regularisation.
            device: Target device.
            verbose: Print per-epoch loss if True.

        Returns:
            List of per-epoch cross-entropy losses.
        """
        if device is None:
            device = next(self.parameters()).device

        # Convert to tensors
        if isinstance(train_image_features, np.ndarray):
            train_image_features = torch.from_numpy(train_image_features.astype(np.float32))
        if isinstance(train_labels, np.ndarray):
            train_labels = torch.from_numpy(train_labels.astype(np.int64))
        if isinstance(text_features, np.ndarray):
            text_features = torch.from_numpy(text_features.astype(np.float32))

        self.to(device)
        img = train_image_features.to(device)
        lbl = train_labels.to(device)
        txt = text_features.to(device)

        optimizer = torch.optim.AdamW(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        losses = []
        self.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            z_a = self.adjusted_weights(txt)             # (C, D)
            logits = img @ z_a.T / self.temperature      # (N, C)
            loss = criterion(logits, lbl)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.item()))
            if verbose and (epoch + 1) % 20 == 0:
                print(f"    epoch {epoch + 1}/{epochs}  loss={losses[-1]:.4f}")

        self.eval()
        return losses

    @torch.no_grad()
    def predict_proba(
        self,
        image_features: np.ndarray | torch.Tensor,
        text_features: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Return (N, C) class probabilities as numpy array."""
        if isinstance(image_features, np.ndarray):
            image_features = torch.from_numpy(image_features.astype(np.float32))
        if isinstance(text_features, np.ndarray):
            text_features = torch.from_numpy(text_features.astype(np.float32))

        device = next(self.parameters()).device
        probs = self.forward(image_features.to(device), text_features.to(device))
        return probs.cpu().numpy()

    @torch.no_grad()
    def predict(
        self,
        image_features: np.ndarray | torch.Tensor,
        text_features: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Return (N,) predicted class indices."""
        return self.predict_proba(image_features, text_features).argmax(axis=1)


class ContextAwareDualAdapter(nn.Module):
    """Second-stage adapter trained on discriminative top-2 descriptions.

    DATViL §3.4: after the base dual-adapter identifies the two most probable
    classes per test image, a second adapter M', R' is trained on
    one-sentence discriminative descriptions for only those two candidates.

    The final refined weight is:
        z_c'^a = (M z_c + α R_c) + β (M' z_c' + α' R_c')

    where z_c' is the embedding of the discriminative description for class c.

    Because the number of candidate pairs for BUSI (3 classes) is only 3,
    the discriminative descriptions are pre-cached and M', R' are trained per
    (class_a, class_b) pair.

    Args:
        embed_dim: Embedding dimension D.
        alpha: Residual scale for the second adapter R'.
        beta: Mixing weight for the discriminative component.
        temperature: Classification temperature τ.
    """

    def __init__(
        self,
        embed_dim: int,
        alpha: float = 0.2,
        beta: float = 0.08,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature

        # Second-stage adapter (2×2 — only for the candidate pair)
        self.M_prime = nn.Parameter(torch.eye(embed_dim))
        self.R_prime = nn.Parameter(torch.zeros(2, embed_dim))  # 2 candidate classes

    def forward(
        self,
        image_features: torch.Tensor,
        base_weights: torch.Tensor,      # (2, D) — already adjusted by DualAdapter
        disc_text_features: torch.Tensor,  # (2, D) — discriminative descriptions
    ) -> torch.Tensor:
        """(N, 2) probabilities for the two candidate classes."""
        z_disc = disc_text_features @ self.M_prime.T + self.alpha * self.R_prime
        z_disc = F.normalize(z_disc, dim=-1)
        z_refined = base_weights + self.beta * z_disc             # (2, D)
        z_refined = F.normalize(z_refined, dim=-1)
        logits = image_features @ z_refined.T / self.temperature  # (N, 2)
        return F.softmax(logits, dim=-1)

    def fit(
        self,
        train_image_features: np.ndarray | torch.Tensor,
        train_labels: np.ndarray | torch.Tensor,
        base_weights: np.ndarray | torch.Tensor,
        disc_text_features: np.ndarray | torch.Tensor,
        epochs: int = 10,
        lr: float = 1e-3,
        device: torch.device | None = None,
    ) -> list[float]:
        """Train M', R' for one candidate pair.

        train_labels should be 0 or 1, indexing into the two candidate classes.
        """
        if device is None:
            device = next(self.parameters()).device

        def to_t(x, dtype=torch.float32):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x.astype(np.float32 if dtype == torch.float32 else np.int64))
            return x

        img = to_t(train_image_features).to(device)
        lbl = to_t(train_labels, torch.int64)
        if isinstance(train_labels, np.ndarray):
            lbl = torch.from_numpy(train_labels.astype(np.int64))
        lbl = lbl.to(device)
        bw = to_t(base_weights).to(device)
        dt = to_t(disc_text_features).to(device)

        self.to(device)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        losses = []
        self.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            probs = self.forward(img, bw, dt)              # (N, 2)
            # Convert probs to logits for stability
            logits = torch.log(probs + 1e-8)
            loss = criterion(logits, lbl)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        self.eval()
        return losses