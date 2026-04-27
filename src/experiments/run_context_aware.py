"""Experiment 8: Context-Aware Top-2 Refinement (DATViL §3.4).

After the dual adapter (Experiment 7) identifies the two most probable classes
per test image, a second pair of adapters M', R' is trained on one-sentence
discriminative descriptions that highlight visual differences between only
those two candidate classes.

Because BUSI has 3 classes, there are only 3 unique candidate pairs:
  (benign, malignant), (benign, normal), (malignant, normal)

These are pre-cached — M', R' is trained once per pair and re-used across
all test images that share the same top-2 candidates.

Protocol:
  - k = 20 shots, 10 seeds (same as Experiment 3)
  - Base adapter from Experiment 7 is re-trained inline
  - Stage-2 refinement applied for each test image
  - Compared against: base dual adapter, linear probe

Run:
    python src/experiments/run_context_aware.py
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
from src.models.dual_adapter import DualAdapter, ContextAwareDualAdapter
from src.experiments.run_llm_prompts import ATTRIBUTE_PROMPTS, build_attribute_text_features


# ---------------------------------------------------------------------------
# Discriminative one-sentence descriptions (DATViL §3.4 style)
# Keyed by frozenset({class_a, class_b}) → {class_a: desc_a, class_b: desc_b}
# ---------------------------------------------------------------------------

DISCRIMINATIVE_DESCRIPTIONS: dict[frozenset, dict[str, str]] = {
    frozenset({"benign", "malignant"}): {
        "benign": (
            "benign breast lesion has smooth well-circumscribed oval margins with "
            "parallel orientation and posterior acoustic enhancement, lacking "
            "spiculation or angular borders"
        ),
        "malignant": (
            "malignant breast tumor has irregular angular spiculated margins with "
            "non-parallel taller-than-wide orientation, posterior acoustic shadowing, "
            "and heterogeneous internal echoes"
        ),
    },
    frozenset({"benign", "normal"}): {
        "benign": (
            "benign lesion appears as a discrete well-circumscribed hypoechoic mass "
            "distinct from the surrounding fibroglandular tissue"
        ),
        "normal": (
            "normal breast tissue shows homogeneous fibroglandular parenchyma with "
            "no focal mass, no architectural distortion, and visible Cooper ligaments"
        ),
    },
    frozenset({"malignant", "normal"}): {
        "malignant": (
            "malignant lesion presents as an irregular hypoechoic mass with "
            "spiculated borders, disrupted Cooper ligaments, and posterior shadowing"
        ),
        "normal": (
            "normal breast parenchyma demonstrates uniform echogenicity with no "
            "irregular mass, no shadowing, and no vascular disturbance"
        ),
    },
}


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
    feats, labels = [], []
    for batch in loader:
        f = model.encode_image(batch["image"]).detach().cpu().numpy()
        feats.append(f)
        labels.append(batch["label"].numpy())
    return np.concatenate(feats), np.concatenate(labels)


def encode_discriminative_descriptions(
    model: BiomedCLIPZeroShot,
) -> dict[frozenset, np.ndarray]:
    """Pre-encode all discriminative descriptions → (2, D) arrays per pair."""
    encoded = {}
    class_names = BUSIDataset.CLASS_NAMES  # ["benign", "malignant", "normal"]

    for pair, descs in DISCRIMINATIVE_DESCRIPTIONS.items():
        ordered = sorted(pair, key=lambda c: class_names.index(c))
        texts = [descs[c] for c in ordered]
        tokens = model.tokenizer(texts).to(model._device)
        with torch.no_grad():
            feats = model.model.encode_text(tokens)
            feats = F.normalize(feats, dim=-1)
        encoded[pair] = feats.detach().cpu().numpy()  # (2, D)

    return encoded


def run_context_aware_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Experiment 8: Context-Aware Top-2 Refinement")
    print("=" * 60)

    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    seeds = config["few_shot"]["seeds"]
    k = 20

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    model = BiomedCLIPZeroShot(device=device)

    print("Building attribute text features...")
    text_feats_t = build_attribute_text_features(model, ATTRIBUTE_PROMPTS)
    text_feats_np = text_feats_t.detach().cpu().numpy()   # (C, D)

    print("Pre-encoding discriminative descriptions...")
    disc_encoded = encode_discriminative_descriptions(model)

    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    print("Extracting image embeddings...")
    train_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=test_idx)
    train_feats, train_labels = extract_embeddings(model, train_ds)
    test_feats, test_labels = extract_embeddings(model, test_ds)
    embed_dim = train_feats.shape[1]
    num_classes = len(BUSIDataset.CLASS_NAMES)

    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    class_names = BUSIDataset.CLASS_NAMES

    # ------------------------------------------------------------------ #
    # Per-seed evaluation
    # ------------------------------------------------------------------ #
    results_by_seed = []

    for seed in seeds:
        print(f"\n-- Seed {seed} --")
        k_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)
        X_tr = train_feats[k_idx]
        y_tr = train_labels[k_idx]

        # ---- Stage 1: Train base dual adapter ----
        base_adapter = DualAdapter(
            embed_dim=embed_dim,
            num_classes=num_classes,
            alpha=0.2,
            temperature=0.07,
        )
        base_adapter.fit(X_tr, y_tr, text_feats_np, epochs=100, lr=2e-4, device=device)

        # ---- Stage 1 predictions: find top-2 per test image ----
        base_probs = base_adapter.predict_proba(test_feats, text_feats_np)   # (N, C)

        # Get adjusted weights from trained adapter for later use
        with torch.no_grad():
            txt_t = torch.from_numpy(text_feats_np.astype(np.float32)).to(device)
            base_weights_np = base_adapter.adjusted_weights(txt_t).cpu().numpy()  # (C, D)

        # ---- Stage 2: context-aware refinement per unique pair ----
        # Pre-train one ContextAwareDualAdapter per pair
        pair_adapters: dict[frozenset, tuple[ContextAwareDualAdapter, list[int]]] = {}
        pair_query_cache: dict[frozenset, int] = {}  # count how many test images use each pair

        for pair, disc_feats in disc_encoded.items():
            ordered = sorted(pair, key=lambda c: class_names.index(c))
            cls_indices = [class_names.index(c) for c in ordered]

            # Filter k-shot data to only the two classes in this pair
            pair_mask = np.isin(y_tr, cls_indices)
            if pair_mask.sum() < 2:
                continue

            X_pair = X_tr[pair_mask]
            # Remap labels to 0/1 within the pair
            y_pair = np.array(
                [cls_indices.index(y_tr[i]) for i in range(len(y_tr)) if pair_mask[i]],
                dtype=np.int64,
            )

            # Base weights for just these two classes
            bw_pair = base_weights_np[cls_indices]   # (2, D)

            ca = ContextAwareDualAdapter(
                embed_dim=embed_dim, alpha=0.2, beta=0.08, temperature=0.07
            )
            ca.fit(X_pair, y_pair, bw_pair, disc_feats, epochs=10, lr=1e-3, device=device)
            pair_adapters[pair] = (ca, cls_indices)

        # ---- Per-image final prediction ----
        final_preds = np.zeros(len(test_labels), dtype=np.int64)
        base_preds = base_probs.argmax(axis=1)

        n_refined = 0
        for i in range(len(test_labels)):
            # Identify top-2 classes from stage 1
            sorted_idx = base_probs[i].argsort()[::-1]
            top1, top2 = int(sorted_idx[0]), int(sorted_idx[1])
            pair_key = frozenset({class_names[top1], class_names[top2]})

            if pair_key in pair_adapters:
                ca, cls_indices = pair_adapters[pair_key]
                bw_pair = base_weights_np[cls_indices]   # (2, D)
                disc_feats = disc_encoded[pair_key]      # (2, D)

                img_f = torch.from_numpy(test_feats[i:i+1].astype(np.float32))
                bw_t = torch.from_numpy(bw_pair.astype(np.float32))
                disc_t = torch.from_numpy(disc_feats.astype(np.float32))

                ca.eval()
                with torch.no_grad():
                    probs_pair = ca.forward(
                        img_f.to(device), bw_t.to(device), disc_t.to(device)
                    ).cpu().numpy()[0]   # (2,)

                winner_local = int(probs_pair.argmax())
                final_preds[i] = cls_indices[winner_local]
                n_refined += 1
            else:
                final_preds[i] = base_preds[i]

        # ---- Linear probe baseline for reference ----
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
        clf.fit(X_tr, y_tr)
        lp_preds = clf.predict(test_feats)
        lp_probs = clf.predict_proba(test_feats)

        # ---- Metrics ----
        # Dummy probs for context-aware (use base probs updated at top-2)
        ca_probs = base_probs.copy()
        for i in range(len(test_labels)):
            sorted_idx = base_probs[i].argsort()[::-1]
            top1, top2 = int(sorted_idx[0]), int(sorted_idx[1])
            pair_key = frozenset({class_names[top1], class_names[top2]})
            if pair_key in pair_adapters:
                ca, cls_indices = pair_adapters[pair_key]
                bw_pair = base_weights_np[cls_indices]
                disc_feats = disc_encoded[pair_key]
                img_f = torch.from_numpy(test_feats[i:i+1].astype(np.float32))
                with torch.no_grad():
                    p2 = ca.forward(
                        img_f.to(device),
                        torch.from_numpy(bw_pair.astype(np.float32)).to(device),
                        torch.from_numpy(disc_feats.astype(np.float32)).to(device),
                    ).cpu().numpy()[0]
                ca_probs[i, cls_indices[0]] = p2[0]
                ca_probs[i, cls_indices[1]] = p2[1]
                # Zero out the third class
                third = [j for j in range(num_classes) if j not in cls_indices][0]
                ca_probs[i, third] = 0.0

        base_metrics = compute_metrics(test_labels, base_preds, base_probs)
        ca_metrics = compute_metrics(test_labels, final_preds, ca_probs)
        lp_metrics = compute_metrics(test_labels, lp_preds, lp_probs)

        print(
            f"  base_adapter: Acc={base_metrics['accuracy']:.3f} "
            f"F1={base_metrics['f1_macro']:.3f}"
        )
        print(
            f"  context_aware: Acc={ca_metrics['accuracy']:.3f} "
            f"F1={ca_metrics['f1_macro']:.3f} "
            f"(refined {n_refined}/{len(test_labels)} images)"
        )
        print(
            f"  linear_probe: Acc={lp_metrics['accuracy']:.3f} "
            f"F1={lp_metrics['f1_macro']:.3f}"
        )

        results_by_seed.append({
            "seed": seed,
            "n_refined": int(n_refined),
            "base_adapter": {
                k2: (float(v) if isinstance(v, (int, float)) else v)
                for k2, v in base_metrics.items() if k2 != "confusion_matrix"
            },
            "context_aware": {
                k2: (float(v) if isinstance(v, (int, float)) else v)
                for k2, v in ca_metrics.items() if k2 != "confusion_matrix"
            },
            "linear_probe": {
                k2: (float(v) if isinstance(v, (int, float)) else v)
                for k2, v in lp_metrics.items() if k2 != "confusion_matrix"
            },
        })

    # ------------------------------------------------------------------ #
    # Aggregate
    # ------------------------------------------------------------------ #
    from src.evaluation.metrics import compute_confidence_interval

    def agg_metric(metric_key, model_key):
        vals = [s[model_key][metric_key] for s in results_by_seed
                if metric_key in s[model_key] and not np.isnan(s[model_key][metric_key])]
        if not vals:
            return {"mean": None}
        mean, lo, hi = compute_confidence_interval(vals)
        return {"mean": float(mean), "ci_lower": float(lo), "ci_upper": float(hi)}

    aggregated = {}
    for model_key in ("base_adapter", "context_aware", "linear_probe"):
        aggregated[model_key] = {
            m: agg_metric(m, model_key)
            for m in ("accuracy", "f1_macro", "auc_roc")
        }

    print("\n=== AGGREGATED (k=20, 10 seeds) ===")
    for model_key, agg in aggregated.items():
        acc = agg["accuracy"]
        f1 = agg["f1_macro"]
        print(f"  [{model_key}] Acc={acc['mean']:.3f} "
              f"[{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}] | "
              f"F1={f1['mean']:.3f}")

    return {
        "per_seed": results_by_seed,
        "aggregated": aggregated,
        "k": k,
    }


def main():
    config = load_config()
    results = run_context_aware_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_8"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"context_aware_{timestamp}.json"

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