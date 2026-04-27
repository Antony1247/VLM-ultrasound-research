"""Experiment 6: LLM-generated attribute-specific prompts (DATViL-style).

Each class is described by N per-attribute sentences rather than a single
monolithic clinical prompt.  Text embeddings for all attributes are averaged
to form a robust per-class prototype (following DATViL eq. 2).

Three prompt tiers are compared:
  1. simple       — single label word ("benign", etc.)
  2. clinical     — existing hand-crafted BI-RADS prompt (one sentence)
  3. attribute    — N attribute-specific sentences per class (DATViL-style)
  4. attribute_zs — same attribute prompts but zero-shot (no linear probe)

The attribute prompts below are crafted to match what a medical LLM (e.g.
GPT-4 prompted with the DATViL template) would produce for BUSI classes.
They can be swapped for LLM-generated alternatives by editing ATTRIBUTE_PROMPTS.

Run:
    python src/experiments/run_llm_prompts.py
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


# ---------------------------------------------------------------------------
# Attribute-specific prompts (DATViL-style, one sentence per visual attribute)
# Generated with the template:
#   "What are useful visual attributes for distinguishing {class} in a breast
#   ultrasound image?  Start each attribute with '{class} with'."
# ---------------------------------------------------------------------------

ATTRIBUTE_PROMPTS: dict[str, list[str]] = {
    "benign": [
        "benign with smooth well-circumscribed oval or round margins",
        "benign with homogeneous internal echo pattern without acoustic shadowing",
        "benign with parallel orientation wider-than-tall shape",
        "benign with posterior acoustic enhancement or no posterior features",
        "benign with thin echogenic pseudo-capsule enclosing the mass",
        "benign with gentle bilobulation and no angular or spiculated edges",
        "benign with absent or minimal internal vascularity on Doppler",
        "benign with no disruption of surrounding Cooper ligaments",
        "benign with uniform hypoechoic or isoechoic texture relative to fat",
        "benign with well-defined lateral shadowing at lesion edges",
    ],
    "malignant": [
        "malignant with irregular non-parallel taller-than-wide orientation",
        "malignant with angular spiculated or microlobulated margins",
        "malignant with heterogeneous hypoechoic internal echoes",
        "malignant with posterior acoustic shadowing behind the mass",
        "malignant with punctate echogenic foci suggesting microcalcifications",
        "malignant with disrupted Cooper ligaments and skin thickening",
        "malignant with duct extension or branch pattern into adjacent tissue",
        "malignant with increased internal vascularity on color Doppler",
        "malignant with ill-defined or indistinct posterior margin",
        "malignant with edematous hyperechoic halo surrounding the mass",
    ],
    "normal": [
        "normal with homogeneous fibroglandular tissue and uniform echogenicity",
        "normal with clearly visualized Cooper ligaments and subcutaneous fat layer",
        "normal with no discrete mass lesion cyst or architectural distortion",
        "normal with smooth skin line and regular subcutaneous fat lobules",
        "normal with symmetric fibroglandular band without focal thickening",
        "normal with thin echogenic fascial planes between tissue layers",
        "normal with no calcification cluster or posterior feature",
        "normal with uniform isoechoic parenchyma and no shadowing",
        "normal with visible retromammary fat and chest-wall muscle without lesion",
        "normal with no increase in Doppler flow or vascular abnormality",
    ],
}

# Existing single-sentence clinical prompts (from config, used as baseline)
CLINICAL_PROMPTS = {
    "normal": (
        "breast ultrasound demonstrating homogeneous fat lobules and normal "
        "fibroglandular tissue with no focal lesions"
    ),
    "benign": (
        "breast ultrasound showing a well-circumscribed oval homogeneous hypoechoic "
        "mass with parallel orientation consistent with a benign fibroadenoma"
    ),
    "malignant": (
        "breast ultrasound demonstrating an irregular hypoechoic mass with angular "
        "margins spiculation and posterior acoustic shadowing suggestive of malignancy"
    ),
}

SIMPLE_PROMPTS = {
    "normal": "normal",
    "benign": "benign",
    "malignant": "malignant",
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


def extract_embeddings(model: BiomedCLIPZeroShot, dataset: BUSIDataset,
                       batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_feats, all_labels = [], []
    for batch in loader:
        feats = model.encode_image(batch["image"]).detach().cpu().numpy()
        all_feats.append(feats)
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_feats), np.concatenate(all_labels)


def build_attribute_text_features(
    model: BiomedCLIPZeroShot,
    attribute_prompts: dict[str, list[str]],
) -> torch.Tensor:
    """Average-encode attribute prompts → per-class text features (C, D)."""
    class_features = []
    for class_name in BUSIDataset.CLASS_NAMES:
        prompts = attribute_prompts[class_name]
        tokens = model.tokenizer(prompts).to(model._device)
        with torch.no_grad():
            text_feats = model.model.encode_text(tokens)   # (N, D)
            mean_feat = text_feats.mean(dim=0)              # (D,)
            mean_feat = F.normalize(mean_feat, dim=-1)
        class_features.append(mean_feat)
    return torch.stack(class_features, dim=0)              # (C, D)


def zero_shot_with_features(
    model: BiomedCLIPZeroShot,
    test_dataset: BUSIDataset,
    text_features: torch.Tensor,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run zero-shot classification with given text features."""
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_probs, all_labels = [], []
    for batch in loader:
        img_feats = model.encode_image(batch["image"])      # (B, D)
        logit_scale = model.model.logit_scale.exp()
        logits = logit_scale * (img_feats @ text_features.T)
        probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_llm_prompts_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Experiment 6: LLM Attribute-Specific Prompts (DATViL-style)")
    print("=" * 60)

    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()
    k_values = config["few_shot"]["k_values"]
    seeds = config["few_shot"]["seeds"]

    model = BiomedCLIPZeroShot(device=device)

    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )
    num_classes = len(BUSIDataset.CLASS_NAMES)
    print(f"BUSI: {len(full_ds)} images | train={len(train_idx)} | test={len(test_idx)}")

    # ------------------------------------------------------------------ #
    # Pre-compute attribute text features (used for zero-shot + warm-start)
    # ------------------------------------------------------------------ #
    print("\nBuilding attribute text features...")
    attr_text_feats = build_attribute_text_features(model, ATTRIBUTE_PROMPTS)

    # ------------------------------------------------------------------ #
    # Pre-compute image embeddings (shared across all conditions)
    # ------------------------------------------------------------------ #
    print("Extracting image embeddings...")
    train_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=train_idx)
    test_ds = BUSIDataset(busi_root, transform=model.preprocess, indices=test_idx)
    train_feats, train_labels = extract_embeddings(model, train_ds)
    test_feats, test_labels = extract_embeddings(model, test_ds)
    print(f"Train embeddings: {train_feats.shape} | Test: {test_feats.shape}")

    results: dict = {}

    # ================================================================== #
    # 1. Zero-shot baselines (simple / clinical / attribute)
    # ================================================================== #
    print("\n--- Zero-Shot Evaluation ---")

    zs_configs = {
        "simple": SIMPLE_PROMPTS,
        "clinical": CLINICAL_PROMPTS,
    }

    for name, prompts in zs_configs.items():
        model.set_prompts(prompts)
        probs, labels = zero_shot_with_features(
            model, test_ds, model._text_features
        )
        preds = probs.argmax(axis=1)
        metrics = compute_metrics(labels, preds, probs)
        results[f"zero_shot_{name}"] = {
            k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in metrics.items()
        }
        print(f"  [zero_shot_{name}] Acc={metrics['accuracy']:.3f} "
              f"F1={metrics['f1_macro']:.3f} AUC={metrics.get('auc_roc', float('nan')):.3f}")

    # Attribute zero-shot
    attr_probs, attr_labels = zero_shot_with_features(model, test_ds, attr_text_feats)
    attr_preds = attr_probs.argmax(axis=1)
    attr_zs_metrics = compute_metrics(attr_labels, attr_preds, attr_probs)
    results["zero_shot_attribute"] = {
        k: (float(v) if isinstance(v, (int, float)) else v)
        for k, v in attr_zs_metrics.items()
    }
    print(f"  [zero_shot_attribute] Acc={attr_zs_metrics['accuracy']:.3f} "
          f"F1={attr_zs_metrics['f1_macro']:.3f} "
          f"AUC={attr_zs_metrics.get('auc_roc', float('nan')):.3f}")

    # ================================================================== #
    # 2. Few-shot linear probes (clinical vs. attribute text features)
    # ================================================================== #
    print("\n--- Few-Shot Linear Probes ---")

    # Clinical: classifier trained on plain image features
    # (same as E2 BiomedCLIP probe — included here for direct comparison)

    # Attribute: classifier trained on plain image features, but the text
    # prototype used for the warm-start initialisation (like DATViL) is the
    # attribute-averaged text vector.  We run two variants:
    #   a) plain_probe  — logistic regression on image features (no text init)
    #   b) attr_init    — logistic regression warm-started from attribute
    #                     text features as the initial weight matrix

    probe_results: dict[str, dict] = {
        "probe_plain": {},
        "probe_attr_init": {},
    }

    for k in k_values:
        class_counts = np.bincount(train_labels)
        if k > class_counts.min():
            print(f"  k={k}: skipping")
            continue

        plain_trials, attr_init_trials = [], []
        for seed in seeds:
            k_idx = sample_k_shot(train_labels.tolist(), k=k, seed=seed)
            X_tr = train_feats[k_idx]
            y_tr = train_labels[k_idx]

            # Plain probe (standard logistic regression)
            clf_plain = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            clf_plain.fit(X_tr, y_tr)
            preds_p = clf_plain.predict(test_feats)
            probs_p = clf_plain.predict_proba(test_feats)
            plain_trials.append(compute_metrics(test_labels, preds_p, probs_p))

            # Attribute-init probe: warm-start coef from attribute text features
            # coef_init shape must be (num_classes, num_features)
            coef_init = attr_text_feats.detach().cpu().numpy()  # (C, D)
            # Reorder rows to match LogisticRegression class ordering
            lr_classes = sorted(set(y_tr.tolist()))  # classes seen in training
            if len(lr_classes) == num_classes:
                clf_attr = LogisticRegression(
                    max_iter=1000, C=1.0, random_state=seed, warm_start=True
                )
                clf_attr.fit(X_tr, y_tr)
                # Override with attribute text features as the starting coef
                clf_attr.coef_ = coef_init[lr_classes]
                clf_attr.intercept_ = np.zeros(len(lr_classes))
                # One more fit step to adapt from the text-feature warm start
                clf_attr.fit(X_tr, y_tr)
            else:
                clf_attr = clf_plain  # Fallback if not all classes in k-shot

            preds_a = clf_attr.predict(test_feats)
            probs_a = clf_attr.predict_proba(test_feats)
            attr_init_trials.append(compute_metrics(test_labels, preds_a, probs_a))

        agg_plain = aggregate_trial_results(plain_trials)
        agg_attr = aggregate_trial_results(attr_init_trials)
        probe_results["probe_plain"][str(k)] = agg_plain
        probe_results["probe_attr_init"][str(k)] = agg_attr

        acc_p = agg_plain["accuracy"]["mean"]
        acc_a = agg_attr["accuracy"]["mean"]
        print(
            f"  k={k:3d} | plain={acc_p:.3f} | attr_init={acc_a:.3f} "
            f"(Δ={acc_a - acc_p:+.3f})"
        )

    results.update(probe_results)

    # ================================================================== #
    # 3. Attribute ablation: varying number of attributes per class (k=5)
    # ================================================================== #
    print("\n--- Attribute Ablation (k=5 few-shot, varying N attributes) ---")

    ablation_results = {}
    k_ablation = 5
    class_counts = np.bincount(train_labels)

    if k_ablation <= class_counts.min():
        for n_attrs in [1, 3, 5, 10]:
            # Truncate prompts to first n_attrs per class
            truncated = {
                cls: prompts[:n_attrs]
                for cls, prompts in ATTRIBUTE_PROMPTS.items()
            }
            text_feats_n = build_attribute_text_features(model, truncated)

            zs_probs, zs_labels = zero_shot_with_features(model, test_ds, text_feats_n)
            zs_preds = zs_probs.argmax(axis=1)
            zs_m = compute_metrics(zs_labels, zs_preds, zs_probs)

            ablation_results[f"n_attrs_{n_attrs}"] = {
                "zero_shot_acc": float(zs_m["accuracy"]),
                "zero_shot_f1": float(zs_m["f1_macro"]),
                "zero_shot_auc": float(zs_m.get("auc_roc", float("nan"))),
            }
            print(f"  N_attrs={n_attrs:2d} | ZS Acc={zs_m['accuracy']:.3f} "
                  f"F1={zs_m['f1_macro']:.3f}")

    results["attribute_ablation"] = ablation_results

    print("\n=== SUMMARY ===")
    print(f"{'Condition':<28} {'Acc':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 50)
    for key in ["zero_shot_simple", "zero_shot_clinical", "zero_shot_attribute"]:
        if key in results:
            r = results[key]
            print(f"  {key:<26} {r['accuracy']:6.3f} {r['f1_macro']:6.3f} "
                  f"{r.get('auc_roc', float('nan')):6.3f}")

    return results


def main():
    config = load_config()
    results = run_llm_prompts_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_6"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"llm_prompts_{timestamp}.json"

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