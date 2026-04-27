"""Multi-prompt ensemble and dual-branch zero-shot classifiers.

Two innovations:

1. **Multi-Prompt Ensemble**: Instead of a single text prompt per class, encodes
   N prompts per class and averages the text embeddings. This smooths out
   prompt sensitivity and typically gains 3-8% over a single best prompt.

2. **Dual-Branch Classifier**: Encodes both the full image and the lesion-masked
   crop, then concatenates (or averages) the two image embeddings before
   computing similarity with text prompts. The full image provides global
   context; the cropped image provides lesion-specific morphology.
"""

import torch
import torch.nn.functional as F
import numpy as np
from .clip_model import BiomedCLIPZeroShot


# Multiple phrasings per class — averaged to form a robust text embedding
ENSEMBLE_PROMPTS = {
    "benign": [
        "breast ultrasound showing a well-circumscribed oval homogeneous hypoechoic mass "
        "with parallel orientation consistent with a benign fibroadenoma",
        "ultrasound image of a benign breast lesion with smooth regular margins and "
        "homogeneous internal echo pattern",
        "breast ultrasound demonstrating a round well-defined hypoechoic nodule with "
        "posterior acoustic enhancement typical of a benign cyst or fibroadenoma",
        "sonography of the breast showing a benign solid mass with circumscribed margins "
        "wider than tall orientation and no suspicious features",
        "breast ultrasound with a benign-appearing oval mass showing parallel orientation "
        "gentle bilobulation and absent vascularity",
    ],
    "malignant": [
        "breast ultrasound demonstrating an irregular hypoechoic mass with angular margins "
        "spiculation and posterior acoustic shadowing suggestive of malignancy",
        "ultrasound image of a malignant breast lesion with non-parallel orientation "
        "ill-defined irregular margins and heterogeneous internal echoes",
        "breast sonography showing a suspicious solid mass taller than wide with "
        "microlobulated or spiculated margins and posterior shadowing",
        "breast ultrasound revealing an irregularly shaped hypoechoic mass with angular "
        "margins internal calcifications and disrupted Cooper ligaments indicating malignancy",
        "sonography of malignant breast tumor showing an irregular mass with "
        "posterior acoustic shadowing duct extension and skin thickening",
    ],
    "normal": [
        "breast ultrasound demonstrating homogeneous fat lobules and normal fibroglandular "
        "tissue with no focal lesions",
        "normal breast ultrasound showing uniform echogenicity of fibroglandular tissue "
        "without any discrete mass cyst or architectural distortion",
        "breast sonography of normal parenchyma with homogeneous background echotexture "
        "and no abnormal findings",
        "ultrasound of normal breast tissue showing Cooper ligaments subcutaneous fat "
        "and fibroglandular layer without focal abnormality",
        "breast ultrasound demonstrating normal glandular tissue with no mass calcification "
        "or suspicious areas identified",
    ],
}


class MultiPromptBiomedCLIP(BiomedCLIPZeroShot):
    """BiomedCLIP with averaged multi-prompt text embeddings per class.

    Text embeddings from multiple phrasings of each class are averaged before
    L2 normalization. The resulting prompt centroid is more robust than any
    single prompt.

    Usage is identical to BiomedCLIPZeroShot — call set_prompts() with a
    dict of class -> list[str], or use the provided ENSEMBLE_PROMPTS default.
    """

    def set_prompts(self, prompts: dict[str, list[str] | str]) -> None:
        """Set and average multi-prompt embeddings.

        Args:
            prompts: Mapping of class_name -> prompt_text OR list of prompt texts.
                     If a single string is passed per class, behaves identically
                     to the parent class (no averaging).
        """
        self._class_names = list(prompts.keys())
        averaged_features = []

        for class_name, class_prompts in prompts.items():
            if isinstance(class_prompts, str):
                class_prompts = [class_prompts]

            tokens = self.tokenizer(class_prompts).to(self._device)
            with torch.no_grad():
                text_features = self.model.encode_text(tokens)  # (K, D)
                # Average across prompts then re-normalize
                mean_feature = text_features.mean(dim=0)  # (D,)
                mean_feature = F.normalize(mean_feature, dim=-1)
            averaged_features.append(mean_feature)

        self._text_features = torch.stack(averaged_features, dim=0)  # (C, D)

    @classmethod
    def with_ensemble_prompts(cls, device=None) -> "MultiPromptBiomedCLIP":
        """Create an instance pre-loaded with the built-in ensemble prompts."""
        model = cls(device=device)
        model.set_prompts(ENSEMBLE_PROMPTS)
        return model


class DualBranchBiomedCLIP(MultiPromptBiomedCLIP):
    """BiomedCLIP zero-shot using both full image and lesion-masked image.

    Two image embeddings (full image, masked crop) are combined before
    computing similarity with text prompts. The combination strategy is
    configurable: 'average', 'max', or 'concat' (requires a learned projection,
    so 'average' and 'max' are preferred for zero-shot).

    For few-shot probing, 'concat' doubles the embedding dimension and can be
    used with the standard LogisticRegression probe.

    Args:
        combination: How to combine the two embeddings. One of:
            - 'average': Simple mean of both L2-normalized embeddings.
            - 'weighted': Weighted sum (alpha * full + (1-alpha) * masked).
            - 'max': Element-wise max (keeps the stronger signal per dimension).
        alpha: Weight for full image embedding when combination='weighted' (0-1).
    """

    def __init__(
        self,
        combination: str = "weighted",
        alpha: float = 0.35,
        device=None,
    ):
        super().__init__(device=device)
        self.combination = combination
        self.alpha = alpha  # Weight given to full-image embedding

    def encode_image_pair(
        self,
        full_images: torch.Tensor,
        masked_images: torch.Tensor,
    ) -> torch.Tensor:
        """Encode and combine full + masked image embeddings.

        Args:
            full_images: (N, C, H, W) full image tensors.
            masked_images: (N, C, H, W) lesion-cropped tensors.

        Returns:
            (N, D) combined embedding.
        """
        full_images = full_images.to(self._device)
        masked_images = masked_images.to(self._device)

        with torch.no_grad():
            full_feats = self.model.encode_image(full_images)
            full_feats = F.normalize(full_feats, dim=-1)

            masked_feats = self.model.encode_image(masked_images)
            masked_feats = F.normalize(masked_feats, dim=-1)

        if self.combination == "average":
            combined = (full_feats + masked_feats) / 2
        elif self.combination == "max":
            combined = torch.max(full_feats, masked_feats)
        else:  # weighted
            combined = self.alpha * full_feats + (1 - self.alpha) * masked_feats

        return F.normalize(combined, dim=-1)

    def classify_pair(
        self,
        full_images: torch.Tensor,
        masked_images: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-shot classify using dual-branch embeddings.

        Returns:
            (N, C) class probabilities.
        """
        if self._text_features is None:
            raise RuntimeError("Call set_prompts() before classify_pair().")

        combined = self.encode_image_pair(full_images, masked_images)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * (combined @ self._text_features.T)
        return F.softmax(logits, dim=-1)

    def embed_pair_concat(
        self,
        full_images: torch.Tensor,
        masked_images: torch.Tensor,
    ) -> np.ndarray:
        """Return concatenated [full | masked] embedding for few-shot probing.

        Doubles the feature dimension — use with a linear probe.
        """
        full_images = full_images.to(self._device)
        masked_images = masked_images.to(self._device)

        with torch.no_grad():
            full_feats = F.normalize(self.model.encode_image(full_images), dim=-1)
            masked_feats = F.normalize(self.model.encode_image(masked_images), dim=-1)

        concat = torch.cat([full_feats, masked_feats], dim=-1)
        return concat.detach().cpu().numpy()
