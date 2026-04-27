"""Experiment 1: Zero-shot classification on BUSI with CLIP and BiomedCLIP."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices
from src.evaluation.metrics import compute_metrics
from src.models.clip_model import BiomedCLIPZeroShot, CLIPZeroShot


def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def run_zero_shot_experiment(config: dict) -> dict:
    """Run zero-shot classification with all prompt types on BUSI."""
    print("=" * 60)
    print("Experiment 1: Zero-Shot Classification on BUSI")
    print("=" * 60)

    # Determine device
    device = _get_device()
    print(f"Using device: {device}")

    # Load BUSI dataset (no transform yet — models have their own)
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    dataset = BUSIDataset(busi_root)
    print(f"BUSI dataset: {len(dataset)} images")

    # Get test split
    _, test_idx = get_train_test_indices(
        dataset.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )
    print(f"Test set: {len(test_idx)} images")

    results = {}
    prompt_types = ["simple", "descriptive", "clinical"]
    busi_prompts = config["prompts"]["busi"]

    # Run each model
    for model_name, model_cls in [("clip", CLIPZeroShot), ("biomedclip", BiomedCLIPZeroShot)]:
        print(f"\n--- {model_name.upper()} ---")
        results[model_name] = {}

        # Create model
        if model_name == "clip":
            model_cfg = config["models"]["clip"]
            model = CLIPZeroShot(
                model_name=model_cfg["name"],
                pretrained=model_cfg["pretrained"],
                device=device,
            )
        else:
            model = BiomedCLIPZeroShot(device=device)

        # Create dataset with model's own preprocessing
        test_dataset = BUSIDataset(
            busi_root,
            transform=model.preprocess,
            indices=test_idx,
        )
        test_loader = DataLoader(
            test_dataset, batch_size=32, shuffle=False, num_workers=0
        )

        for prompt_type in prompt_types:
            prompts = busi_prompts[prompt_type]
            # Map class names to match dataset ordering
            ordered_prompts = {
                cls: prompts[cls]
                for cls in BUSIDataset.CLASS_NAMES
                if cls in prompts
            }
            model.set_prompts(ordered_prompts)

            all_probs = []
            all_labels = []

            for batch in test_loader:
                images = batch["image"]
                labels = batch["label"]
                probs = model.classify(images)
                all_probs.append(probs.detach().cpu().numpy())
                all_labels.append(labels.numpy())

            all_probs = np.concatenate(all_probs)
            all_labels = np.concatenate(all_labels)
            preds = all_probs.argmax(axis=1)

            metrics = compute_metrics(all_labels, preds, all_probs)
            results[model_name][prompt_type] = metrics

            print(
                f"  {prompt_type:12s} | "
                f"Acc: {metrics['accuracy']:.3f} | "
                f"F1: {metrics['f1_macro']:.3f} | "
                f"AUC: {metrics.get('auc_roc', float('nan')):.3f}"
            )

    return results


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    config = load_config()
    results = run_zero_shot_experiment(config)

    # Save results
    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_1"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"zero_shot_{timestamp}.json"

    # Convert numpy types for JSON serialization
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
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':<12} {'Prompt':<12} {'Accuracy':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 52)
    for model_name in results:
        for prompt_type in results[model_name]:
            m = results[model_name][prompt_type]
            print(
                f"{model_name:<12} {prompt_type:<12} "
                f"{m['accuracy']:8.3f} {m['f1_macro']:8.3f} "
                f"{m.get('auc_roc', float('nan')):8.3f}"
            )


if __name__ == "__main__":
    main()
