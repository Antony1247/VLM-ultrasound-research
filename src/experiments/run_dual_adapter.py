"""Experiment 7: Dual Adapter Tuning (DATViL-style) on BUSI.

Compares against the linear probe baseline (Experiment 2):
  - DualAdapter — M (prior-dependent) + R (prior-independent)
  - Uses attribute-specific text features from Experiment 6 as the
    initial text prototype (DATViL eq. 2)
  - Same k-shot protocol: k ∈ {1, 5, 10, 20, 50}, 10 seeds, BUSI test set

Run:
    python src/experiments/run_dual_adapter.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.evaluation.metrics import aggregate_trial_results, compute_metrics
from src.models.clip_model import BiomedCLIPZeroShot
from src.models.dual_adapter import DualAdapter
from src.experiments.run_llm_prompts import ATTRIBUTE_PROMPTS, build_attribute_text_features


def load_config(path=None):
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


def extract_embeddings(model, dataset, batch_size=32):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_feats, all_labels = [], []
    for batch in loader:
        feats = model.encode_image(batch["image"]).detach().cpu().numpy()
        all_feats.append(feats)
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_feats), np.concatenate(all_labels)


def run_dual_adapter_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Experiment 7: Dual Adapter Tuning (DATViL-style)")
    print("=" * 60)

    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    k_values = config["few_shot"]["k_values"]
    seeds = config["few_shot"]["seeds"]

    # ------------------------------------------------------------------ #
    # Setup: shared encoder, text features, image embeddings
    # ------------------------------------------------------------------ #
    model = BiomedCLIPZeroShot(device=device)
    embed_dim = 512  # BiomedCLIP ViT-B/16

    # Build attribute-averaged text features (DATViL eq. 2)
    print("Building attribute text features...")
    text_feats_t = build_attribute_text_features(model, ATTRIBUTE_PROMPTS)  # (C, D)
    text_feats_np = text_feats_t.detach().cpu().numpy()

    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    print("Extracting image embeddings (frozen BiomedCLIP encoder)...")
    train_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=test_idx)
    train_feats, train_labels = extract_embeddings(model, train_ds)
    test_feats, test_labels = extract_embeddings(model, test_ds)
    print(f"Train: {train_feats.shape}  Test: {test_feats.shape}")

    # Detect embed_dim from actual features
    embed_dim = train_feats.shape[1]

    # Free encoder memory
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    num_classes = len(BUSIDataset.CLASS_NAMES)
    results: dict = {}

    # ================================================================== #
    # DualAdapter — M + R
    # ================================================================== #
    print("\n--- DualAdapter (M + R) ---")
    da_results: dict[str, dict] = {}

    for k in k_values:
        class_counts = np.bincount(train_labels)
        if k > class_counts.min():
            print(f"  k={k}: skipping")
            continue

        trial_results = []
        for seed in seeds:
            k_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)
            X_tr = train_feats[k_idx]
            y_tr = train_labels[k_idx]

            adapter = DualAdapter(
                embed_dim=embed_dim,
                num_classes=num_classes,
                alpha=0.2,
                temperature=0.07,
            )
            adapter.fit(
                X_tr, y_tr, text_feats_np,
                epochs=100,
                lr=2e-4,
                weight_decay=1e-4,
                device=device,
            )

            probs = adapter.predict_proba(test_feats, text_feats_np)
            preds = probs.argmax(axis=1)
            trial_results.append(compute_metrics(test_labels, preds, probs))

        agg = aggregate_trial_results(trial_results)
        da_results[str(k)] = {"aggregated": agg, "trials": trial_results}
        acc = agg["accuracy"]
        f1 = agg["f1_macro"]
        print(
            f"  k={k:3d} | Acc: {acc['mean']:.3f} "
            f"[{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}] | "
            f"F1: {f1['mean']:.3f}"
        )

    results["dual_adapter"] = da_results

    # ================================================================== #
    # Linear probe baseline (same features — for direct comparison)
    # ================================================================== #
    print("\n--- Linear Probe Baseline ---")
    lp_results: dict[str, dict] = {}

    for k in k_values:
        class_counts = np.bincount(train_labels)
        if k > class_counts.min():
            continue

        trial_results = []
        for seed in seeds:
            k_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)
            X_tr = train_feats[k_idx]
            y_tr = train_labels[k_idx]

            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            clf.fit(X_tr, y_tr)
            preds = clf.predict(test_feats)
            probs = clf.predict_proba(test_feats)
            trial_results.append(compute_metrics(test_labels, preds, probs))

        agg = aggregate_trial_results(trial_results)
        lp_results[str(k)] = {"aggregated": agg, "trials": trial_results}
        acc = agg["accuracy"]
        print(
            f"  k={k:3d} | Acc: {acc['mean']:.3f} "
            f"[{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}]"
        )

    results["linear_probe"] = lp_results

    # ================================================================== #
    # Ablation: alpha sweep at k=5
    # ================================================================== #
    print("\n--- Alpha Ablation (k=5) ---")
    alpha_ablation = {}
    k_abl = 5
    if k_abl <= np.bincount(train_labels).min():
        for alpha in [0.05, 0.1, 0.2, 0.5, 1.0]:
            trial_results = []
            for seed in seeds:
                k_idx = sample_k_shot(train_labels.tolist(), k=k_abl, seed=seed)
                adapter = DualAdapter(
                    embed_dim=embed_dim,
                    num_classes=num_classes,
                    alpha=alpha,
                    temperature=0.07,
                )
                adapter.fit(
                    train_feats[k_idx], train_labels[k_idx],
                    text_feats_np,
                    epochs=100, lr=2e-4, device=device,
                )
                probs = adapter.predict_proba(test_feats, text_feats_np)
                preds = probs.argmax(axis=1)
                trial_results.append(compute_metrics(test_labels, preds, probs))

            agg = aggregate_trial_results(trial_results)
            alpha_ablation[str(alpha)] = agg
            print(f"  α={alpha:.2f} | Acc={agg['accuracy']['mean']:.3f}")

    results["alpha_ablation"] = alpha_ablation

    # ================================================================== #
    # Summary table
    # ================================================================== #
    print("\n" + "=" * 70)
    print("SUMMARY — Mean Accuracy (DualAdapter vs LinearProbe)")
    print("=" * 70)
    print(f"{'Model':<22}", end="")
    for k in k_values:
        print(f"{'k=' + str(k):>12}", end="")
    print()
    print("-" * 82)
    for model_name, res in [("dual_adapter", da_results), ("linear_probe", lp_results)]:
        print(f"{model_name:<22}", end="")
        for k in k_values:
            ks = str(k)
            if ks in res:
                acc = res[ks]["aggregated"]["accuracy"]
                ci = (acc["ci_upper"] - acc["ci_lower"]) / 2
                print(f"  {acc['mean']:.3f}±{ci:.3f}", end="")
            else:
                print(f"{'---':>12}", end="")
        print()

    return results


def main():
    config = load_config()
    results = run_dual_adapter_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_7"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"dual_adapter_{timestamp}.json"

    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=convert)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()