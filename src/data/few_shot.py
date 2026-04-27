"""Utilities for few-shot sampling and train/test splitting."""

import random
from collections import defaultdict

from sklearn.model_selection import train_test_split


def get_train_test_indices(
    labels: list[int],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Stratified train/test split, returning index lists."""
    indices = list(range(len(labels)))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    return train_idx, test_idx


def sample_k_shot(
    labels: list[int],
    k: int,
    seed: int = 0,
    allowed_indices: list[int] | None = None,
) -> list[int]:
    """Sample k examples per class from labels.

    Args:
        labels: Class label for each sample.
        k: Number of samples per class.
        seed: Random seed.
        allowed_indices: If provided, only sample from these positions.

    Returns:
        List of selected indices (positions within labels / allowed_indices).
    """
    rng = random.Random(seed)

    if allowed_indices is None:
        allowed_indices = list(range(len(labels)))

    by_class: dict[int, list[int]] = defaultdict(list)
    for pos, idx in enumerate(allowed_indices):
        by_class[labels[idx]].append(pos)

    selected: list[int] = []
    for cls_indices in by_class.values():
        chosen = rng.sample(cls_indices, min(k, len(cls_indices)))
        selected.extend(chosen)

    return selected
