"""ResNet-50 baseline models for few-shot classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .base import BaseModel


class ResNetFewShot(BaseModel):
    """ResNet-50 fine-tuned on few-shot data.

    Supports training from scratch or from ImageNet-pretrained weights.
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        device: torch.device | None = None,
    ):
        if device is None:
            device = _get_default_device()
        self._device = device
        self.num_classes = num_classes

        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
        else:
            weights = None

        self.model = models.resnet50(weights=weights)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.model = self.model.to(device)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Extract features from the penultimate layer."""
        images = images.to(self._device)
        # Forward through all layers except fc
        x = self.model.conv1(images)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def classify(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self._device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(images)
        return F.softmax(logits, dim=-1)

    def get_device(self) -> torch.device:
        return self._device

    def to(self, device: torch.device) -> "ResNetFewShot":
        self._device = device
        self.model = self.model.to(device)
        return self

    def train_few_shot(
        self,
        train_loader: torch.utils.data.DataLoader,
        epochs: int = 50,
        lr: float = 0.001,
    ) -> list[float]:
        """Train the model on few-shot data. Returns per-epoch losses."""
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        losses = []

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                images = batch["image"].to(self._device)
                labels = batch["label"].to(self._device)

                optimizer.zero_grad()
                logits = self.model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            losses.append(epoch_loss / max(n_batches, 1))

        self.model.eval()
        return losses


def _get_default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
