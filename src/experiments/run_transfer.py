"""Experiment 10: Cross-Dataset Transfer to Thyroid Ultrasound.

Tests whether models trained on BUSI (breast ultrasound) generalize to thyroid
ultrasound without any thyroid-specific training data.

Three evaluation tracks:
  Track A — Zero-shot: BiomedCLIP + best prompt (clinical / attribute)
             applied directly to ThyroidCancer dataset.
             Tests: CLIP vs BiomedCLIP × simple / clinical / attribute prompts

  Track B — Few-shot adaptation: Linear probe trained on k thyroid samples
             (k ∈ {5, 10, 20}), 5 seeds. Evaluates how quickly each VLM
             adapts to a new domain.

  Track C — BUSI-adapter transfer: Takes the Dual Adapter from Experiment 7
             (trained on BUSI k=20) and evaluates it zero-shot on thyroid.
             Tests whether BUSI-domain adapter generalises.

All comparisons report accuracy, macro-F1, and AUC-ROC.

Dataset used: ThyroidCancer (benign / malignant, binary classification).
Falls back gracefully if the dataset path is not found.

Run:
    python src/experiments/run_transfer.py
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

from src.data.thyroid_dataset import ThyroidCancerDataset
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.evaluation.metrics import aggregate_trial_results, compute_metrics
from src.models.clip_model import BiomedCLIPZeroShot, CLIPZeroShot
from src.models.dual_adapter import DualAdapter
from src.experiments.run_llm_prompts import ATTRIBUTE_PROMPTS, build_attribute_text_features


# ---------------------------------------------------------------------------
# Thyroid-specific prompts
# ---------------------------------------------------------------------------

THYROID_ATTRIBUTE_PROMPTS: dict[str, list[str]] = {
    "benign": [
        "benign thyroid nodule with smooth well-defined margins and regular shape",
        "benign thyroid nodule with isoechoic or hyperechoic texture relative to normal parenchyma",
        "benign colloid cyst with anechoic content and posterior acoustic enhancement",
        "benign nodule with comet-tail artifacts and no suspicious calcifications",
        "benign thyroid lesion with soft regular contour and absent vascularity",
        "benign adenomatous nodule with peripheral halo and parallel orientation",
        "benign thyroid nodule with wider-than-tall shape and well-circumscribed border",
    ],
    "malignant": [
        "malignant thyroid nodule with irregular ill-defined margins and spiculation",
        "papillary thyroid carcinoma with solid hypoechoic content and microcalcifications",
        "malignant thyroid lesion taller-than-wide with non-parallel orientation",
        "malignant nodule with disrupted thyroid capsule and extrathyroidal extension",
        "thyroid carcinoma with increased internal vascularity and irregular borders",
        "malignant thyroid tumor with punctate echogenic foci and posterior shadowing",
        "suspicious thyroid nodule with heterogeneous echogenicity and irregular calcifications",
    ],
}

THYROID_CLINICAL_PROMPTS = {
    "benign": (
        "thyroid ultrasound showing a well-defined isoechoic or hyperechoic nodule "
        "with smooth margins and regular shape consistent with a benign colloid nodule"
    ),
    "malignant": (
        "thyroid ultrasound demonstrating a solid hypoechoic nodule with irregular "
        "margins microcalcifications and taller-than-wide shape suggestive of "
        "papillary thyroid carcinoma"
    ),
}

THYROID_SIMPLE_PROMPTS = {
    "benign": "benign thyroid nodule",
    "malignant": "malignant thyroid nodule",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def zero_shot_evaluate(
    model: BiomedCLIPZeroShot,
    prompts: dict[str, str],
    test_dataset,
    batch_size: int = 32,
) -> dict:
    """Run zero-shot classification and return metrics dict."""
    model.set_prompts(prompts)
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_probs, all_labels = [], []
    for batch in loader:
        probs = model.classify(batch["image"]).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels)
    preds = probs_arr.argmax(axis=1)
    return compute_metrics(labels_arr, preds, probs_arr)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_transfer_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Experiment 10: Cross-Dataset Transfer to Thyroid Ultrasound")
    print("=" * 60)

    device = _get_device()
    thyroid_root = Path(config["data"]["thyroid_cancer_root"]).expanduser()

    if not thyroid_root.exists():
        print(f"WARNING: Thyroid dataset not found at {thyroid_root}")
        print("Skipping experiment. Set 'thyroid_cancer_root' in configs/default.yaml")
        return {"error": f"Dataset not found: {thyroid_root}"}

    # Load dataset
    full_thyroid = ThyroidCancerDataset(thyroid_root)
    if len(full_thyroid) == 0:
        print(f"WARNING: No images found in {thyroid_root}")
        return {"error": "No images found"}

    print(f"ThyroidCancer: {len(full_thyroid)} images, "
          f"classes: {ThyroidCancerDataset.CLASS_NAMES}")

    # Train/test split (80/20)
    train_idx, test_idx = get_train_test_indices(
        full_thyroid.labels,
        test_size=0.2,
        seed=config["data"]["split_seed"],
    )
    num_classes = len(ThyroidCancerDataset.CLASS_NAMES)
    print(f"Split: train={len(train_idx)}, test={len(test_idx)}")

    results: dict = {}

    # ================================================================== #
    # Track A: Zero-shot evaluation
    # ================================================================== #
    print("\n=== Track A: Zero-Shot Evaluation ===")

    # --- BiomedCLIP ---
    biomedclip = BiomedCLIPZeroShot(device=device)
    test_ds = ThyroidCancerDataset(thyroid_root, transform=biomedclip.preprocess, indices=test_idx)

    zs_results = {}
    for prompt_name, prompts in [
        ("simple", THYROID_SIMPLE_PROMPTS),
        ("clinical", THYROID_CLINICAL_PROMPTS),
    ]:
        m = zero_shot_evaluate(biomedclip, prompts, test_ds)
        zs_results[f"biomedclip_{prompt_name}"] = {
            k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in m.items() if k != "confusion_matrix"
        }
        print(f"  [BiomedCLIP {prompt_name}] Acc={m['accuracy']:.3f} "
              f"F1={m['f1_macro']:.3f} AUC={m.get('auc_roc', float('nan')):.3f}")

    # Attribute prompts for thyroid
    thyroid_text_feats = build_attribute_text_features(biomedclip, THYROID_ATTRIBUTE_PROMPTS)
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    all_probs, all_labels = [], []
    for batch in loader:
        img_feats = biomedclip.encode_image(batch["image"])
        logit_scale = biomedclip.model.logit_scale.exp()
        logits = logit_scale * (img_feats @ thyroid_text_feats.T)
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
    attr_probs = np.concatenate(all_probs)
    attr_labels = np.concatenate(all_labels)
    attr_m = compute_metrics(attr_labels, attr_probs.argmax(axis=1), attr_probs)
    zs_results["biomedclip_attribute"] = {
        k: (float(v) if isinstance(v, (int, float)) else v)
        for k, v in attr_m.items() if k != "confusion_matrix"
    }
    print(f"  [BiomedCLIP attribute] Acc={attr_m['accuracy']:.3f} "
          f"F1={attr_m['f1_macro']:.3f} AUC={attr_m.get('auc_roc', float('nan')):.3f}")

    # --- CLIP (general domain) ---
    clip_model = CLIPZeroShot(
        model_name=config["models"]["clip"]["name"],
        pretrained=config["models"]["clip"]["pretrained"],
        device=device,
    )
    test_ds_clip = ThyroidCancerDataset(thyroid_root, transform=clip_model.preprocess, indices=test_idx)
    for prompt_name, prompts in [
        ("simple", THYROID_SIMPLE_PROMPTS),
        ("clinical", THYROID_CLINICAL_PROMPTS),
    ]:
        m = zero_shot_evaluate(clip_model, prompts, test_ds_clip)
        zs_results[f"clip_{prompt_name}"] = {
            k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in m.items() if k != "confusion_matrix"
        }
        print(f"  [CLIP {prompt_name}] Acc={m['accuracy']:.3f} "
              f"F1={m['f1_macro']:.3f} AUC={m.get('auc_roc', float('nan')):.3f}")
    del clip_model

    results["zero_shot"] = zs_results

    # ================================================================== #
    # Track B: Few-shot adaptation (linear probe on thyroid features)
    # ================================================================== #
    print("\n=== Track B: Few-Shot Adaptation ===")

    print("Extracting BiomedCLIP thyroid embeddings...")
    thyroid_train_ds = ThyroidCancerDataset(thyroid_root, transform=biomedclip.preprocess, indices=train_idx)
    thyroid_test_ds = ThyroidCancerDataset(thyroid_root, transform=biomedclip.preprocess, indices=test_idx)
    train_feats, train_labels = extract_embeddings(biomedclip, thyroid_train_ds)
    test_feats, test_labels_arr = extract_embeddings(biomedclip, thyroid_test_ds)
    embed_dim = train_feats.shape[1]
    print(f"  Train: {train_feats.shape} | Test: {test_feats.shape}")

    k_values = [5, 10, 20]
    seeds = config["few_shot"]["seeds"]
    few_shot_results: dict[str, dict] = {}

    for k in k_values:
        class_counts = np.bincount(train_labels)
        if k > class_counts.min():
            print(f"  k={k}: skipping (min class = {class_counts.min()})")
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
            trial_results.append(compute_metrics(test_labels_arr, preds, probs))

        agg = aggregate_trial_results(trial_results)
        few_shot_results[str(k)] = {"aggregated": agg, "trials": trial_results}
        acc = agg["accuracy"]
        f1 = agg["f1_macro"]
        print(
            f"  k={k:3d} | Acc={acc['mean']:.3f} "
            f"[{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}] | "
            f"F1={f1['mean']:.3f}"
        )

    results["few_shot"] = few_shot_results

    # ================================================================== #
    # Track C: BUSI-trained Dual Adapter → thyroid zero-shot transfer
    # ================================================================== #
    print("\n=== Track C: BUSI Dual Adapter → Thyroid Transfer ===")

    from src.data.datasets import BUSIDataset
    busi_root = Path(config["data"]["busi_root"]).expanduser()

    if busi_root.exists():
        # Build BUSI attribute text features (same as E7)
        from src.experiments.run_llm_prompts import ATTRIBUTE_PROMPTS as BUSI_ATTR_PROMPTS
        print("Building BUSI attribute text features...")
        busi_text_feats = build_attribute_text_features(biomedclip, BUSI_ATTR_PROMPTS)
        busi_text_np = busi_text_feats.detach().cpu().numpy()

        # Extract BUSI training embeddings
        print("Extracting BUSI embeddings for adapter training...")
        busi_full_ds = BUSIDataset(busi_root)
        busi_train_idx, _ = get_train_test_indices(
            busi_full_ds.labels,
            test_size=config["data"]["test_split"],
            seed=config["data"]["split_seed"],
        )
        busi_train_ds = BUSIDataset(busi_root, transform=biomedclip.preprocess,
                                    indices=busi_train_idx)
        busi_feats, busi_labels = extract_embeddings(biomedclip, busi_train_ds)

        # Train dual adapter on BUSI k=20
        busi_num_classes = len(BUSIDataset.CLASS_NAMES)
        k_busi = 20
        seed_busi = 0
        k_idx_busi = sample_k_shot(busi_labels.tolist(), k=k_busi, seed=seed_busi)

        busi_adapter = DualAdapter(
            embed_dim=embed_dim,
            num_classes=busi_num_classes,
            alpha=0.2,
            temperature=0.07,
        )
        busi_adapter.fit(
            busi_feats[k_idx_busi], busi_labels[k_idx_busi],
            busi_text_np,
            epochs=100, lr=2e-4, device=device,
        )
        print("  BUSI adapter trained.")

        # Build thyroid text features using thyroid-specific attribute prompts
        thyroid_text_feats_for_adapter = build_attribute_text_features(
            biomedclip, THYROID_ATTRIBUTE_PROMPTS
        )
        thyroid_text_np = thyroid_text_feats_for_adapter.detach().cpu().numpy()

        # Create a fresh DualAdapter with thyroid num_classes but transfer M from BUSI
        # (Only M transfers — it is domain-agnostic; R is class-specific so we reset)
        thyroid_adapter = DualAdapter(
            embed_dim=embed_dim,
            num_classes=num_classes,  # 2 for thyroid
            alpha=0.2,
            temperature=0.07,
        )
        # Transfer M (prior-dependent transformer) from BUSI-trained adapter
        with torch.no_grad():
            thyroid_adapter.M.copy_(busi_adapter.M)

        # Evaluate thyroid adapter with transferred M (zero-shot — no thyroid training)
        thyroid_probs = thyroid_adapter.predict_proba(test_feats, thyroid_text_np)
        thyroid_preds = thyroid_probs.argmax(axis=1)
        transfer_m_metrics = compute_metrics(test_labels_arr, thyroid_preds, thyroid_probs)
        print(
            f"  [M-transfer zero-shot] Acc={transfer_m_metrics['accuracy']:.3f} "
            f"F1={transfer_m_metrics['f1_macro']:.3f}"
        )

        # Baseline: DualAdapter with identity M (no BUSI pretraining)
        identity_adapter = DualAdapter(embed_dim=embed_dim, num_classes=num_classes,
                                       alpha=0.2, temperature=0.07)
        id_probs = identity_adapter.predict_proba(test_feats, thyroid_text_np)
        id_preds = id_probs.argmax(axis=1)
        id_metrics = compute_metrics(test_labels_arr, id_preds, id_probs)
        print(
            f"  [Identity adapter (no transfer)] Acc={id_metrics['accuracy']:.3f} "
            f"F1={id_metrics['f1_macro']:.3f}"
        )

        results["busi_adapter_transfer"] = {
            "m_transfer": {
                k: (float(v) if isinstance(v, (int, float)) else v)
                for k, v in transfer_m_metrics.items() if k != "confusion_matrix"
            },
            "identity_baseline": {
                k: (float(v) if isinstance(v, (int, float)) else v)
                for k, v in id_metrics.items() if k != "confusion_matrix"
            },
        }
    else:
        print(f"  BUSI dataset not found at {busi_root}; skipping Track C.")
        results["busi_adapter_transfer"] = {"error": "BUSI dataset not found"}

    # ================================================================== #
    # Summary
    # ================================================================== #
    print("\n=== SUMMARY ===")
    print(f"{'Condition':<36} {'Acc':>7} {'F1':>7} {'AUC':>7}")
    print("-" * 60)
    for cond, r in results.get("zero_shot", {}).items():
        print(f"  {cond:<34} {r.get('accuracy', float('nan')):7.3f} "
              f"{r.get('f1_macro', float('nan')):7.3f} "
              f"{r.get('auc_roc', float('nan')):7.3f}")
    for k_str, r in results.get("few_shot", {}).items():
        acc = r["aggregated"]["accuracy"]["mean"]
        f1 = r["aggregated"]["f1_macro"]["mean"]
        print(f"  biomedclip_probe_k{k_str:<17} {acc:7.3f} {f1:7.3f}   ---")

    return results


def main():
    config = load_config()
    results = run_transfer_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_10"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"transfer_{timestamp}.json"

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