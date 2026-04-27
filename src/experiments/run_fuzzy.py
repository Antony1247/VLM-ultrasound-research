"""Experiment 3: Fuzzy clinical decision support system evaluation."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.fuzzy.inference import (
    ASSESSMENT_CATEGORIES,  # noqa: F401
    FuzzyClinicalDecision,
)
from src.models.clip_model import BiomedCLIPZeroShot


def load_config(path: str | Path | None = None) -> dict:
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


def get_biomedclip_probs(
    config: dict,
    k: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get BiomedCLIP linear probe probabilities on BUSI test set.

    Args:
        config: Experiment configuration.
        k: Number of shots per class.
        seed: Random seed for k-shot sampling.

    Returns train_probs, test_probs, test_labels.
    """
    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()

    model = BiomedCLIPZeroShot(device=device)
    full_dataset = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_dataset.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    # Extract embeddings
    train_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=test_idx)

    def extract(ds):
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        feats, labs = [], []
        for batch in loader:
            f = model.encode_image(batch["image"]).detach().cpu().numpy()
            feats.append(f)
            labs.append(batch["label"].numpy())
        return np.concatenate(feats), np.concatenate(labs)

    train_features, train_labels = extract(train_ds)
    test_features, test_labels = extract(test_ds)

    # Free model memory
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    k_shot_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(train_features[k_shot_idx], train_labels[k_shot_idx])

    test_probs = clf.predict_proba(test_features)
    train_probs = clf.predict_proba(train_features)

    return train_probs, test_probs, test_labels


def evaluate_clinical_alignment(
    categories: list[str],
    labels: np.ndarray,
    class_names: list[str],
) -> dict:
    """Evaluate whether fuzzy categories match expected BI-RADS ranges."""
    # Expected BI-RADS mapping per ground truth class
    expected_ranges = {
        "benign": {"likely_benign", "probably_benign"},
        "malignant": {"suspicious", "highly_suspicious"},
        "normal": {"likely_benign", "probably_benign"},
    }

    results = {}
    for cls_idx, cls_name in enumerate(class_names):
        mask = labels == cls_idx
        cls_categories = [categories[i] for i in range(len(categories)) if mask[i]]
        n_total = sum(mask)

        expected = expected_ranges[cls_name]
        n_correct = sum(1 for c in cls_categories if c in expected)
        n_indeterminate = sum(1 for c in cls_categories if c == "indeterminate")

        # Count distribution across categories
        dist = {}
        for cat in ASSESSMENT_CATEGORIES:
            dist[cat] = sum(1 for c in cls_categories if c == cat)

        results[cls_name] = {
            "total": n_total,
            "correct_range": n_correct,
            "correct_pct": n_correct / n_total if n_total > 0 else 0,
            "indeterminate": n_indeterminate,
            "indeterminate_pct": n_indeterminate / n_total if n_total > 0 else 0,
            "distribution": dist,
        }

    return results


def evaluate_safety(
    categories: list[str],
    probs: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """Evaluate how many misclassifications are flagged as indeterminate."""
    argmax_preds = probs.argmax(axis=1)
    correct_mask = argmax_preds == labels
    incorrect_mask = ~correct_mask

    n_total = len(labels)
    n_correct = correct_mask.sum()
    n_incorrect = incorrect_mask.sum()

    # Of incorrect predictions, how many does fuzzy flag as indeterminate?
    incorrect_categories = [categories[i] for i in range(n_total) if incorrect_mask[i]]
    n_flagged = sum(1 for c in incorrect_categories if c == "indeterminate")

    # Of correct predictions, how many are confident (not indeterminate)?
    correct_categories = [categories[i] for i in range(n_total) if correct_mask[i]]
    n_confident_correct = sum(1 for c in correct_categories if c != "indeterminate")

    return {
        "total": n_total,
        "argmax_correct": int(n_correct),
        "argmax_incorrect": int(n_incorrect),
        "argmax_accuracy": float(n_correct / n_total),
        "incorrect_flagged_indeterminate": n_flagged,
        "incorrect_flagged_pct": n_flagged / n_incorrect if n_incorrect > 0 else 0,
        "correct_confident": n_confident_correct,
        "correct_confident_pct": n_confident_correct / n_correct if n_correct > 0 else 0,
    }


def run_fuzzy_experiment(config: dict) -> dict:
    """Run the full fuzzy system evaluation across multiple seeds."""
    print("=" * 60)
    print("Experiment 3: Fuzzy Clinical Decision Support")
    print("=" * 60)

    seeds = list(range(config["few_shot"].get("n_trials", 10)))
    k = 20

    ablation_configs = [
        ("full", True, True),
        ("no_benign", False, True),
        ("malignancy_only", False, False),
    ]

    # Collect per-seed results for each ablation
    all_seed_results: dict[str, list[dict]] = {name: [] for name, _, _ in ablation_configs}

    for seed in seeds:
        print(f"\n{'='*40} Seed {seed} {'='*40}")
        print("Getting BiomedCLIP probe predictions...")
        _, test_probs, test_labels = get_biomedclip_probs(config, k=k, seed=seed)
        print(f"Test set: {len(test_labels)} samples")

        for name, use_benign, use_entropy in ablation_configs:
            fis = FuzzyClinicalDecision.from_data(
                test_probs, use_benign=use_benign, use_entropy=use_entropy
            )
            scores, categories = fis.predict(test_probs)
            safety = evaluate_safety(categories, test_probs, test_labels)
            alignment = evaluate_clinical_alignment(
                list(categories), test_labels, list(BUSIDataset.CLASS_NAMES)
            )

            all_seed_results[name].append({
                "seed": seed,
                "safety": safety,
                "alignment": alignment,
                "score_stats": {
                    "mean": float(scores.mean()),
                    "std": float(scores.std()),
                    "min": float(scores.min()),
                    "max": float(scores.max()),
                },
            })

            s = safety
            print(f"  [{name}] Flagged: {s['incorrect_flagged_pct']:.1%}, "
                  f"Confident: {s['correct_confident_pct']:.1%}")

    # Aggregate across seeds
    from src.evaluation.metrics import compute_confidence_interval
    results = {}
    for name, _, _ in ablation_configs:
        seed_data = all_seed_results[name]
        flagged_pcts = [d["safety"]["incorrect_flagged_pct"] for d in seed_data]
        confident_pcts = [d["safety"]["correct_confident_pct"] for d in seed_data]

        flag_mean, flag_lo, flag_hi = compute_confidence_interval(flagged_pcts)
        conf_mean, conf_lo, conf_hi = compute_confidence_interval(confident_pcts)

        # Aggregate alignment by summing counts across seeds
        aggregated_alignment = {}
        for cls_name in BUSIDataset.CLASS_NAMES:
            total = sum(d["alignment"][cls_name]["total"] for d in seed_data)
            dist = {
                cat: sum(d["alignment"][cls_name]["distribution"][cat] for d in seed_data)
                for cat in ASSESSMENT_CATEGORIES
            }
            aggregated_alignment[cls_name] = {"total": total, "distribution": dist}

        results[name] = {
            "seeds": seed_data,
            "aggregated": {
                "flagged_pct": {"mean": flag_mean, "ci_lower": flag_lo, "ci_upper": flag_hi},
                "confident_pct": {"mean": conf_mean, "ci_lower": conf_lo, "ci_upper": conf_hi},
            },
            "alignment": aggregated_alignment,
        }

        print(f"\n--- {name.upper()} (aggregated) ---")
        print(f"  Flagged: {flag_mean:.1%} [{flag_lo:.1%}, {flag_hi:.1%}]")
        print(f"  Confident: {conf_mean:.1%} [{conf_lo:.1%}, {conf_hi:.1%}]")

    return results


def main():
    config = load_config()
    results = run_fuzzy_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_3"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"fuzzy_{timestamp}.json"

    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=convert)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
