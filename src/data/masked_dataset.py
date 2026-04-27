"""BUSI dataset variant that returns masked (lesion-focused) images.

For each image, the corresponding segmentation mask is loaded, and the image
is cropped to the bounding box of the lesion region, then resized back to the
target size. This focuses embeddings on lesion morphology rather than background.

A dual-branch variant also returns both the full image and the masked crop,
so models can use both representations (concatenated embeddings).
"""

import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset


def _find_mask_path(img_path: Path) -> Path | None:
    """Return the mask file for a given image, or None if not found."""
    stem = img_path.stem  # e.g. "benign (1)"
    mask_path = img_path.parent / f"{stem}_mask{img_path.suffix}"
    return mask_path if mask_path.exists() else None


def _crop_to_mask(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Crop image to the bounding box of the mask region.

    If the mask is empty (no lesion annotated), returns the full image.
    """
    mask_arr = np.array(mask.convert("L"))
    rows = np.any(mask_arr > 0, axis=1)
    cols = np.any(mask_arr > 0, axis=0)

    if not rows.any():
        return image  # Empty mask — fall back to full image

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Add a small margin (5% of bounding box size) to avoid clipping lesion edge
    h, w = mask_arr.shape
    margin_r = max(5, int((rmax - rmin) * 0.05))
    margin_c = max(5, int((cmax - cmin) * 0.05))
    rmin = max(0, rmin - margin_r)
    rmax = min(h - 1, rmax + margin_r)
    cmin = max(0, cmin - margin_c)
    cmax = min(w - 1, cmax + margin_c)

    return image.crop((cmin, rmin, cmax + 1, rmax + 1))


class MaskedBUSIDataset(Dataset):
    """BUSI dataset that returns lesion-cropped images.

    Returns the image cropped to the lesion bounding box. If no mask is found
    for an image, falls back to the full image.

    Args:
        root: Path to BUSI dataset root (contains benign/, malignant/, normal/).
        transform: Torchvision transform applied after cropping.
        indices: Optional subset of sample indices.
        dual_branch: If True, returns both the full image and the masked crop
                     as a tuple (full_tensor, masked_tensor). Useful for
                     dual-embedding concatenation experiments.
        full_transform: Transform for the full image in dual_branch mode.
                        Defaults to ``transform`` if not provided.
    """

    CLASS_NAMES = ["benign", "malignant", "normal"]

    def __init__(
        self,
        root: str | Path,
        transform=None,
        indices: list[int] | None = None,
        dual_branch: bool = False,
        full_transform=None,
    ):
        self.root = Path(root)
        self.transform = transform
        self.dual_branch = dual_branch
        self.full_transform = full_transform or transform

        self._samples: list[tuple[Path, int]] = []
        for label_idx, class_name in enumerate(self.CLASS_NAMES):
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    if "_mask" not in img_path.stem:
                        self._samples.append((img_path, label_idx))

        if indices is not None:
            self._samples = [self._samples[i] for i in indices]

    @property
    def labels(self) -> list[int]:
        return [label for _, label in self._samples]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label = self._samples[idx]
        image = Image.open(img_path).convert("RGB")

        mask_path = _find_mask_path(img_path)
        if mask_path is not None:
            mask = Image.open(mask_path)
            cropped = _crop_to_mask(image, mask)
        else:
            cropped = image

        if self.dual_branch:
            full = self.full_transform(image) if self.full_transform else image
            masked = self.transform(cropped) if self.transform else cropped
            return {"image": full, "masked_image": masked, "label": label}

        result = self.transform(cropped) if self.transform else cropped
        return {"image": result, "label": label}


def extract_morphological_features(img_path: Path) -> dict[str, float]:
    """Extract shape descriptors from the lesion mask.

    These features capture morphological properties that differentiate malignant
    (irregular, angular) from benign (round, well-circumscribed) lesions.

    Features:
        - area_ratio: Mask area / image area
        - compactness: 4π·area / perimeter² (1.0 = perfect circle, lower = irregular)
        - aspect_ratio: Width / Height of bounding box (higher = elongated)
        - solidity: Mask area / convex hull area (lower = more irregular border)

    Returns:
        Dict of feature_name -> float, or zeros if no mask found.
    """
    zeros = {"area_ratio": 0.0, "compactness": 0.0, "aspect_ratio": 1.0, "solidity": 0.0}

    mask_path = _find_mask_path(img_path)
    if mask_path is None:
        return zeros

    mask_arr = np.array(Image.open(mask_path).convert("L")) > 0
    if not mask_arr.any():
        return zeros

    total_pixels = mask_arr.size
    area = float(mask_arr.sum())
    area_ratio = area / total_pixels

    # Bounding box aspect ratio
    rows = np.where(np.any(mask_arr, axis=1))[0]
    cols = np.where(np.any(mask_arr, axis=0))[0]
    bbox_h = float(rows[-1] - rows[0] + 1)
    bbox_w = float(cols[-1] - cols[0] + 1)
    aspect_ratio = bbox_w / bbox_h if bbox_h > 0 else 1.0

    # Perimeter via edge detection (count boundary pixels)
    from scipy.ndimage import binary_erosion
    eroded = binary_erosion(mask_arr)
    perimeter = float((mask_arr & ~eroded).sum())
    compactness = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

    # Solidity via convex hull
    try:
        from scipy.spatial import ConvexHull
        coords = np.column_stack(np.where(mask_arr))
        if len(coords) >= 4:
            hull = ConvexHull(coords)
            solidity = area / hull.volume  # hull.volume is area in 2D
        else:
            solidity = 1.0
    except Exception:
        solidity = 1.0

    return {
        "area_ratio": float(np.clip(area_ratio, 0, 1)),
        "compactness": float(np.clip(compactness, 0, 1)),
        "aspect_ratio": float(np.clip(aspect_ratio, 0.1, 5.0)),
        "solidity": float(np.clip(solidity, 0, 1)),
    }
