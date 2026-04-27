"""Dataset loaders for thyroid ultrasound datasets.

Supports two datasets configured in default.yaml:

TN3K (Thyroid Nodule 3K):
    Expects the directory structure:
        root/
            trainval/
                image/
                    00000.jpg  ...
                mask/
                    00000.png  ...
            test/
                image/
                mask/
    Binary labels are derived from mask filenames; all images are treated as
    containing thyroid tissue (benign or malignant based on a companion label
    file if available, otherwise inferred from nodule size).
    Since TN3K provides only segmentation masks without class labels, we treat
    all images as "contains nodule" and use the binary classification
    benign vs malignant based on a simple heuristic: TN3K images are used
    for zero-shot / few-shot testing only.

ThyroidCancer (Kaggle thyroid cancer classification):
    Expects the directory structure:
        root/
            benign/   (or Benign/)
                *.jpg / *.png
            malignant/  (or Malignant/)
                *.jpg / *.png
    Two classes: benign (0), malignant (1).
"""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class ThyroidCancerDataset(Dataset):
    """Binary thyroid cancer classification dataset (benign / malignant).

    Expects:
        root/
            benign/     (or Benign/ — case-insensitive search)
                *.jpg / *.png / *.jpeg
            malignant/
                *.jpg / *.png / *.jpeg

    Compatible with the same pipeline as BUSIDataset.
    """

    CLASS_NAMES = ["benign", "malignant"]

    def __init__(
        self,
        root: str | Path,
        transform=None,
        indices: list[int] | None = None,
        split: str = "all",
    ):
        self.root = Path(root)
        self.transform = transform
        self._samples: list[tuple[Path, int]] = []

        for label_idx, class_name in enumerate(self.CLASS_NAMES):
            # Case-insensitive directory search
            class_dir = self._find_class_dir(class_name)
            if class_dir is None:
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    if "_mask" not in img_path.stem:
                        self._samples.append((img_path, label_idx))

        if indices is not None:
            self._samples = [self._samples[i] for i in indices]

    def _find_class_dir(self, class_name: str) -> Path | None:
        """Find class directory case-insensitively."""
        for candidate in self.root.iterdir():
            if candidate.is_dir() and candidate.name.lower() == class_name.lower():
                return candidate
        return None

    @property
    def labels(self) -> list[int]:
        return [label for _, label in self._samples]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label = self._samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": label}


class TN3KDataset(Dataset):
    """TN3K thyroid nodule dataset (binary: no_nodule=0 / has_nodule=1).

    Since TN3K does not provide class labels (only segmentation masks), we
    assign:
      - label 0 ("no_nodule") for images whose mask is entirely black (empty)
      - label 1 ("has_nodule") for images with a non-empty segmentation mask

    This makes TN3K useful for testing whether models can detect the *presence*
    of a thyroid nodule, but not for malignancy classification.

    Expects:
        root/
            trainval/
                image/  *.jpg
                mask/   *.png
            test/
                image/
                mask/
    """

    CLASS_NAMES = ["no_nodule", "has_nodule"]

    def __init__(
        self,
        root: str | Path,
        transform=None,
        indices: list[int] | None = None,
        split: str = "test",
    ):
        import numpy as np

        self.root = Path(root)
        self.transform = transform
        self._samples: list[tuple[Path, int]] = []

        split_dir = self.root / split
        if not split_dir.exists():
            # Try alternate names
            for alt in ("trainval", "train", "val", "test", ""):
                alt_dir = self.root / alt if alt else self.root
                if (alt_dir / "image").exists():
                    split_dir = alt_dir
                    break

        img_dir = split_dir / "image"
        mask_dir = split_dir / "mask"

        if not img_dir.exists():
            return

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue

            # Determine label from mask (empty mask → no_nodule)
            mask_path = mask_dir / img_path.stem
            # Try common mask suffixes
            found_mask = None
            for suffix in (".png", ".jpg", ".jpeg", img_path.suffix):
                candidate = mask_dir / f"{img_path.stem}{suffix}"
                if candidate.exists():
                    found_mask = candidate
                    break

            if found_mask is not None:
                mask_arr = np.array(Image.open(found_mask).convert("L"))
                label = 1 if mask_arr.any() else 0
            else:
                label = 1  # Assume has nodule if no mask found

            self._samples.append((img_path, label))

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
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": label}