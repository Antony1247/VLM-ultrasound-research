"""Experiment 2: Few-shot classification with linear probes and ResNet baselines."""

import json
import sys
import time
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
from src.data.transforms import get_clip_transform, get_resnet_transform
from src.evaluation.metrics import aggregate_trial_results, compute_metrics
from src.models.clip_model import BiomedCLIPZeroShot, CLIPZeroShot
from src.models.resnet_model import ResNetFewShot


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


def extract_embeddings(
    model,
    dataset: BUSIDataset,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract image embeddings from a VLM for all images in dataset."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_features = []
    all_labels = []

    for batch in loader:
        images = batch["image"]
        labels = batch["label"]
        features = model.encode_image(images)
        all_features.append(features.detach().cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_features), np.concatenate(all_labels)


def run_linear_probe_trial(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    k: int,
    seed: int,
    train_indices: list[int],
) -> dict:
    """Run a single linear probe trial for a given k and seed."""
    # Sample k-shot from training features
    k_shot_idx = sample_k_shot(
        train_labels.tolist(), k=k, seed=seed,
        allowed_indices=list(range(len(train_labels))),
    )

    X_train = train_features[k_shot_idx]
    y_train = train_labels[k_shot_idx]

    clf = LogisticRegression(max_iter=1000, random_state=seed, C=1.0)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(test_features)
    y_prob = clf.predict_proba(test_features)

    return compute_metrics(test_labels, y_pred, y_prob)


def run_resnet_trial(
    busi_root: Path,
    all_labels: list[int],
    train_idx: list[int],
    test_idx: list[int],
    k: int,
    seed: int,
    num_classes: int,
    pretrained: bool,
    config: dict,
    device: torch.device,
) -> dict:
    """Run a single ResNet few-shot trial."""
    # Sample k-shot indices from training set
    train_labels = [all_labels[i] for i in train_idx]
    k_shot_local = sample_k_shot(train_labels, k=k, seed=seed)
    k_shot_global = [train_idx[i] for i in k_shot_local]

    resnet_cfg = config["models"]["resnet"]

    # Create train dataset with augmentation
    train_dataset = BUSIDataset(
        busi_root,
        transform=get_resnet_transform(training=True),
        indices=k_shot_global,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(resnet_cfg["batch_size"], len(train_dataset)),
        shuffle=True,
        num_workers=0,
    )

    # Create test dataset
    test_dataset = BUSIDataset(
        busi_root,
        transform=get_resnet_transform(training=False),
        indices=test_idx,
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    # Train
    model = ResNetFewShot(
        num_classes=num_classes,
        pretrained=pretrained,
        device=device,
    )
    model.train_few_shot(
        train_loader,
        epochs=resnet_cfg["epochs"],
        lr=resnet_cfg["lr"],
    )

    # Evaluate
    all_probs = []
    all_labels_test = []
    for batch in test_loader:
        probs = model.classify(batch["image"])
        all_probs.append(probs.detach().cpu().numpy())
        all_labels_test.append(batch["label"].numpy())

    all_probs = np.concatenate(all_probs)
    all_labels_test = np.concatenate(all_labels_test)
    preds = all_probs.argmax(axis=1)

    return compute_metrics(all_labels_test, preds, all_probs)


def run_few_shot_experiment(config: dict) -> dict:
    """Run the full few-shot experiment across all models and k-values."""
    print("=" * 60)
    print("Experiment 2: Few-Shot Classification on BUSI")
    print("=" * 60)

    device = _get_device()
    print(f"Using device: {device}")

    busi_root = Path(config["data"]["busi_root"]).expanduser()
    k_values = config["few_shot"]["k_values"]
    seeds = config["few_shot"]["seeds"]

    # Get train/test split
    full_dataset = BUSIDataset(busi_root)
    all_labels = full_dataset.labels
    train_idx, test_idx = get_train_test_indices(
        all_labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )
    num_classes = len(BUSIDataset.CLASS_NAMES)
    print(f"BUSI: {len(full_dataset)} images, train={len(train_idx)}, test={len(test_idx)}")

    results = {}

    # ---- VLM Linear Probes ----
    for model_name, model_factory in [
        ("clip_probe", lambda: CLIPZeroShot(
            model_name=config["models"]["clip"]["name"],
            pretrained=config["models"]["clip"]["pretrained"],
            device=device,
        )),
        ("biomedclip_probe", lambda: BiomedCLIPZeroShot(device=device)),
    ]:
        print(f"\n--- {model_name.upper()} ---")
        print("Extracting embeddings...")
        model = model_factory()

        # Full dataset with model's preprocessing
        full_ds = BUSIDataset(busi_root, transform=model.preprocess)
        train_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=train_idx)
        test_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=test_idx)

        train_features, train_labels = extract_embeddings(model, train_ds)
        test_features, test_labels = extract_embeddings(model, test_ds)
        print(f"  Train embeddings: {train_features.shape}, Test: {test_features.shape}")

        # Free model memory
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        results[model_name] = {}
        for k in k_values:
            # Check if k is feasible
            class_counts = np.bincount(train_labels)
            if k > class_counts.min():
                print(f"  k={k}: skipping (min class has {class_counts.min()} samples)")
                continue

            trial_results = []
            for seed in seeds:
                metrics = run_linear_probe_trial(
                    train_features, train_labels,
                    test_features, test_labels,
                    k=k, seed=seed, train_indices=train_idx,
                )
                trial_results.append(metrics)

            agg = aggregate_trial_results(trial_results)
            results[model_name][str(k)] = {
                "aggregated": agg,
                "trials": trial_results,
            }

            acc = agg["accuracy"]
            f1 = agg["f1_macro"]
            print(
                f"  k={k:3d} | "
                f"Acc: {acc['mean']:.3f} [{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}] | "
                f"F1: {f1['mean']:.3f} [{f1['ci_lower']:.3f}, {f1['ci_upper']:.3f}]"
            )

    # ---- ResNet Baselines ----
    for model_name, pretrained in [
        ("resnet_scratch", False),
        ("resnet_pretrained", True),
    ]:
        print(f"\n--- {model_name.upper()} ---")
        results[model_name] = {}

        for k in k_values:
            class_counts = [0] * num_classes
            for i in train_idx:
                class_counts[all_labels[i]] += 1
            if k > min(class_counts):
                print(f"  k={k}: skipping (min class has {min(class_counts)} samples)")
                continue

            trial_results = []
            t0 = time.time()
            for seed in seeds:
                metrics = run_resnet_trial(
                    busi_root, all_labels, train_idx, test_idx,
                    k=k, seed=seed,
                    num_classes=num_classes,
                    pretrained=pretrained,
                    config=config,
                    device=device,
                )
                trial_results.append(metrics)

            elapsed = time.time() - t0
            agg = aggregate_trial_results(trial_results)
            results[model_name][str(k)] = {
                "aggregated": agg,
                "trials": trial_results,
            }

            acc = agg["accuracy"]
            f1 = agg["f1_macro"]
            print(
                f"  k={k:3d} | "
                f"Acc: {acc['mean']:.3f} [{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}] | "
                f"F1: {f1['mean']:.3f} [{f1['ci_lower']:.3f}, {f1['ci_upper']:.3f}] | "
                f"{elapsed:.1f}s"
            )

    return results


def main():
    config = load_config()
    results = run_few_shot_experiment(config)

    # Save results
    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_2"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"few_shot_{timestamp}.json"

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

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY — Mean Accuracy (95% CI)")
    print("=" * 70)
    print(f"{'Model':<22} ", end="")
    k_values = config["few_shot"]["k_values"]
    for k in k_values:
        print(f"{'k=' + str(k):>12}", end="")
    print()
    print("-" * 82)

    for model_name in results:
        print(f"{model_name:<22} ", end="")
        for k in k_values:
            k_str = str(k)
            if k_str in results[model_name]:
                acc = results[model_name][k_str]["aggregated"]["accuracy"]
                print(f"  {acc['mean']:.3f}±{(acc['ci_upper']-acc['ci_lower'])/2:.3f}", end="")
            else:
                print(f"{'---':>12}", end="")
        print()


if __name__ == "__main__":
    main()
