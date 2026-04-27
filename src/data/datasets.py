"""Dataset classes for ultrasound image datasets."""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class BUSIDataset(Dataset):
    """Breast Ultrasound Images (BUSI) dataset.

    Expects the directory structure:
        root/
            benign/
                benign (1).png
                benign (1)_mask.png
                ...
            malignant/
                ...
            normal/
                ...
    """

    CLASS_NAMES = ["benign", "malignant", "normal"]

    def __init__(
        self,
        root: str | Path,
        transform=None,
        indices: list[int] | None = None,
    ):
        self.root = Path(root)
        self.transform = transform

        # Collect all image paths (exclude mask files)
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
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": label}
