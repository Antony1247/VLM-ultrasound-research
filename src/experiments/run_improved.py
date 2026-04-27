"""Experiment 4 — Improved pipeline combining all innovations.

Innovations evaluated:
  A. Multi-prompt ensemble zero-shot (vs. single clinical prompt)
  B. Dual-branch embeddings: full image + lesion-masked crop
  C. Enhanced fuzzy system with prototype distance + morphological inputs
  D. Hierarchical classification: Normal-vs-Abnormal → Benign-vs-Malignant

Run:
    python src/experiments/run_improved.py
"""

import json
import logging
import sys
import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from src.data.datasets import BUSIDataset
from src.data.masked_dataset import MaskedBUSIDataset, extract_morphological_features
from src.data.few_shot import get_train_test_indices, sample_k_shot
from src.evaluation.metrics import compute_metrics, aggregate_trial_results
from src.fuzzy.enhanced_inference import (
    EnhancedFuzzyDecision,
    compute_entropy,
    compute_softmax_margin,
)
from src.models.ensemble_clip import (
    MultiPromptBiomedCLIP,
    DualBranchBiomedCLIP,
    ENSEMBLE_PROMPTS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
BUSI_ROOT = Path.home() / "var/data/busi/Dataset_BUSI_with_GT"
RESULTS_DIR = Path("results/experiment_4")
K_SHOTS = [1, 5, 10, 20, 50]
N_TRIALS = 10
SEEDS = list(range(N_TRIALS))
BATCH_SIZE = 32
DEVICE = (
    torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available()
    else torch.device("cpu")
)
CLASS_NAMES = ["benign", "malignant", "normal"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _collate(batch):
    imgs = torch.stack([b["image"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch])
    return imgs, labels


def _collate_dual(batch):
    full = torch.stack([b["image"] for b in batch])
    masked = torch.stack([b["masked_image"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch])
    return full, masked, labels


def extract_embeddings_single(model, dataset, batch_size=32):
    """Extract single-branch embeddings from a CLIPZeroShot model."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)
    all_embs, all_labels = [], []
    for imgs, labels in loader:
        embs = model.encode_image(imgs).detach().cpu().numpy()
        all_embs.append(embs)
        all_labels.extend(labels.numpy())
    return np.concatenate(all_embs), np.array(all_labels)


def extract_embeddings_dual(model: DualBranchBiomedCLIP, dataset, batch_size=32):
    """Extract concatenated dual-branch embeddings."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_dual)
    all_embs, all_labels = [], []
    for full, masked, labels in loader:
        embs = model.embed_pair_concat(full, masked)
        all_embs.append(embs)
        all_labels.extend(labels.numpy())
    return np.concatenate(all_embs), np.array(all_labels)


def extract_probs_dual(model: DualBranchBiomedCLIP, dataset, batch_size=32):
    """Zero-shot probabilities using dual-branch classify_pair."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_dual)
    all_probs, all_labels = [], []
    for full, masked, labels in loader:
        probs = model.classify_pair(full, masked).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.extend(labels.numpy())
    return np.concatenate(all_probs), np.array(all_labels)


def get_morphological_features(dataset: MaskedBUSIDataset) -> list[dict]:
    """Extract morphological features for every sample in the dataset."""
    features = []
    for img_path, _ in dataset._samples:
        features.append(extract_morphological_features(img_path))
    return features


# ── Experiment A: Multi-Prompt Ensemble Zero-Shot ─────────────────────────────

def run_experiment_a(train_idx, test_idx):
    """Compare single clinical prompt vs. multi-prompt ensemble."""
    log.info("=== Experiment A: Multi-Prompt Ensemble Zero-Shot ===")

    # Baseline: single best clinical prompt (from Experiment 1 results)
    from src.models.clip_model import BiomedCLIPZeroShot
    single_model = BiomedCLIPZeroShot(device=DEVICE)
    single_model.set_prompts({
        "benign": "breast ultrasound showing a well-circumscribed oval homogeneous hypoechoic mass with parallel orientation consistent with a benign fibroadenoma",
        "malignant": "breast ultrasound demonstrating an irregular hypoechoic mass with angular margins spiculation and posterior acoustic shadowing suggestive of malignancy",
        "normal": "breast ultrasound demonstrating homogeneous fat lobules and normal fibroglandular tissue with no focal lesions",
    })

    # Ensemble: 5 prompts per class averaged
    ensemble_model = MultiPromptBiomedCLIP.with_ensemble_prompts(device=DEVICE)

    results = {}
    for name, model in [("single_clinical", single_model), ("multi_prompt_ensemble", ensemble_model)]:
        test_ds = BUSIDataset(BUSI_ROOT, transform=model.preprocess, indices=test_idx)
        loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=_collate)
        all_probs, all_labels = [], []
        for imgs, labels in loader:
            probs = model.classify(imgs).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.numpy())
        probs_arr = np.concatenate(all_probs)
        labels_arr = np.array(all_labels)
        preds = probs_arr.argmax(axis=1)
        metrics = compute_metrics(labels_arr, preds, probs_arr)
        results[name] = {k: (float(v) if isinstance(v, (int, float)) else v)
                         for k, v in metrics.items()}
        log.info(f"  {name}: acc={metrics['accuracy']:.3f}, f1={metrics['f1_macro']:.3f}")

    return results


# ── Experiment B: Dual-Branch Few-Shot Probe ──────────────────────────────────

def run_experiment_b(train_idx, test_idx):
    """Dual-branch (full + masked) embeddings for few-shot linear probe."""
    log.info("=== Experiment B: Dual-Branch Few-Shot Probe ===")

    dual_model = DualBranchBiomedCLIP(combination="weighted", alpha=0.35, device=DEVICE)
    # Also set prompts for zero-shot comparison
    dual_model.set_prompts(ENSEMBLE_PROMPTS)

    # Full dataset for embedding extraction
    full_ds = MaskedBUSIDataset(
        BUSI_ROOT,
        transform=dual_model.preprocess,
        dual_branch=True,
        indices=None,
    )
    log.info("Extracting dual-branch embeddings for all samples...")
    all_embs, all_labels = extract_embeddings_dual(dual_model, full_ds, BATCH_SIZE)

    train_embs = all_embs[train_idx]
    train_labels = all_labels[train_idx]
    test_embs = all_embs[test_idx]
    test_labels = all_labels[test_idx]

    results = {}
    for k in K_SHOTS:
        trial_results = []
        for seed in SEEDS:
            shot_idx = sample_k_shot(train_labels.tolist(), k, seed=seed,
                                     allowed_indices=list(range(len(train_labels))))
            X_train = train_embs[shot_idx]
            y_train = train_labels[shot_idx]
            X_test = test_embs
            y_test = test_labels

            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)
            trial_results.append(compute_metrics(y_test, preds, probs))

        results[str(k)] = aggregate_trial_results(trial_results)
        acc = results[str(k)]["accuracy"]["mean"]
        f1 = results[str(k)]["f1_macro"]["mean"]
        log.info(f"  k={k:2d}: acc={acc:.3f}, f1={f1:.3f}")

    return results


# ── Experiment C: Enhanced Fuzzy with Prototype Distance + Morphology ─────────

def run_experiment_c(train_idx, test_idx):
    """Enhanced fuzzy system with prototype distances and morphological features."""
    log.info("=== Experiment C: Enhanced Fuzzy System ===")

    model = MultiPromptBiomedCLIP.with_ensemble_prompts(device=DEVICE)

    # Extract embeddings for entire dataset
    full_ds = BUSIDataset(BUSI_ROOT, transform=model.preprocess)
    log.info("Extracting single-branch embeddings...")
    all_embs, all_labels = extract_embeddings_single(model, full_ds, BATCH_SIZE)

    train_embs = all_embs[train_idx]
    train_labels = all_labels[train_idx]
    test_embs = all_embs[test_idx]
    test_labels = all_labels[test_idx]

    # Softmax probabilities for test set (using ensemble zero-shot for initial probs)
    test_ds = BUSIDataset(BUSI_ROOT, transform=model.preprocess, indices=test_idx)
    loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=_collate)
    all_probs = []
    for imgs, _ in loader:
        probs = model.classify(imgs).detach().cpu().numpy()
        all_probs.append(probs)
    test_probs = np.concatenate(all_probs)

    # Morphological features for test set
    masked_ds = MaskedBUSIDataset(BUSI_ROOT, indices=test_idx)
    log.info("Extracting morphological features...")
    morph_features = get_morphological_features(masked_ds)

    results = {}
    for mode in ("prototype", "morphological", "combined"):
        trial_scores, trial_cats = [], []
        for seed in SEEDS:
            # Build prototypes from k=20 training samples
            k = 20
            shot_idx = sample_k_shot(train_labels.tolist(), k, seed=seed,
                                     allowed_indices=list(range(len(train_labels))))
            proto_embs = train_embs[shot_idx]
            proto_labels = train_labels[shot_idx]

            fuzzy = EnhancedFuzzyDecision.from_data(
                test_probs,
                embeddings=test_embs,
                train_embeddings=proto_embs,
                train_labels=proto_labels,
                mode=mode,
            )

            scores, cats = fuzzy.predict(
                test_probs,
                embeddings=test_embs if mode in ("prototype", "combined") else None,
                morphological_features=morph_features if mode in ("morphological", "combined") else None,
            )

            # Safety metrics
            preds = test_probs.argmax(axis=1)
            correct_mask = (preds == test_labels)
            incorrect_mask = ~correct_mask
            indeterminate_mask = np.array([c == "indeterminate" for c in cats])

            incorrect_flagged = (incorrect_mask & indeterminate_mask).sum()
            incorrect_flagged_pct = incorrect_flagged / incorrect_mask.sum() if incorrect_mask.any() else 0.0

            correct_confident = (correct_mask & ~indeterminate_mask).sum()
            correct_confident_pct = correct_confident / correct_mask.sum() if correct_mask.any() else 0.0

            # Per-class alignment
            class_alignment = {}
            for c, cname in enumerate(CLASS_NAMES):
                class_mask = (test_labels == c)
                if not class_mask.any():
                    continue
                # "Correct range" for malignant = suspicious/highly_suspicious
                # for benign/normal = likely_benign/probably_benign
                if cname == "malignant":
                    correct_range = {"suspicious", "highly_suspicious"}
                else:
                    correct_range = {"likely_benign", "probably_benign"}
                cats_for_class = [cats[i] for i in np.where(class_mask)[0]]
                correct_pct = sum(1 for c_ in cats_for_class if c_ in correct_range) / len(cats_for_class)
                indeterminate_pct = sum(1 for c_ in cats_for_class if c_ == "indeterminate") / len(cats_for_class)
                class_alignment[cname] = {
                    "correct_pct": float(correct_pct),
                    "indeterminate_pct": float(indeterminate_pct),
                }

            trial_scores.append({
                "incorrect_flagged_pct": float(incorrect_flagged_pct),
                "correct_confident_pct": float(correct_confident_pct),
                "class_alignment": class_alignment,
            })

        # Aggregate over seeds
        def mean_val(key):
            return float(np.mean([t[key] for t in trial_scores]))

        results[mode] = {
            "incorrect_flagged_pct": mean_val("incorrect_flagged_pct"),
            "correct_confident_pct": mean_val("correct_confident_pct"),
            "class_alignment": {
                cname: {
                    "correct_pct": float(np.mean([t["class_alignment"][cname]["correct_pct"]
                                                   for t in trial_scores])),
                    "indeterminate_pct": float(np.mean([t["class_alignment"][cname]["indeterminate_pct"]
                                                         for t in trial_scores])),
                }
                for cname in CLASS_NAMES
            },
        }
        log.info(
            f"  {mode}: flagged={results[mode]['incorrect_flagged_pct']:.3f}, "
            f"confident={results[mode]['correct_confident_pct']:.3f}, "
            f"malignant_alignment={results[mode]['class_alignment']['malignant']['correct_pct']:.3f}"
        )

    return results


# ── Experiment D: Hierarchical Two-Stage Classification ───────────────────────

def run_experiment_d(train_idx, test_idx):
    """Two-stage: Normal-vs-Abnormal, then Benign-vs-Malignant.

    Stage 1 is easy (normal tissue looks very different).
    Stage 2 focuses only on the hard malignant/benign decision.
    Expected improvement: malignant recall.
    """
    log.info("=== Experiment D: Hierarchical Two-Stage Classification ===")

    model = MultiPromptBiomedCLIP.with_ensemble_prompts(device=DEVICE)
    full_ds = BUSIDataset(BUSI_ROOT, transform=model.preprocess)
    all_embs, all_labels = extract_embeddings_single(model, full_ds, BATCH_SIZE)

    train_embs = all_embs[train_idx]
    train_labels = all_labels[train_idx]
    test_embs = all_embs[test_idx]
    test_labels = all_labels[test_idx]

    # CLASS_NAMES = ["benign"=0, "malignant"=1, "normal"=2]
    # Stage 1 binary label: 0=abnormal (benign/malignant), 1=normal
    stage1_train = (train_labels == 2).astype(int)
    stage1_test = (test_labels == 2).astype(int)

    results = {}
    for k in K_SHOTS:
        trial_results = []
        for seed in SEEDS:
            shot_idx = sample_k_shot(train_labels.tolist(), k, seed=seed,
                                     allowed_indices=list(range(len(train_labels))))
            X_train = train_embs[shot_idx]
            y_train_3 = train_labels[shot_idx]
            y_train_s1 = (y_train_3 == 2).astype(int)

            # Stage 1: Normal vs Abnormal
            clf1 = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            clf1.fit(X_train, y_train_s1)
            stage1_preds = clf1.predict(test_embs)  # 0=abnormal, 1=normal

            # Stage 2: Among samples predicted abnormal, classify Benign vs Malignant
            abnormal_mask = (stage1_preds == 0)
            final_preds = np.where(stage1_preds == 1, 2, -1)  # normal=2, unknown=-1

            if abnormal_mask.sum() > 0:
                # Only train stage 2 on benign/malignant samples
                bm_mask = (y_train_3 != 2)
                if bm_mask.sum() >= 2:
                    clf2 = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
                    clf2.fit(X_train[bm_mask], y_train_3[bm_mask])
                    stage2_preds = clf2.predict(test_embs[abnormal_mask])
                    final_preds[abnormal_mask] = stage2_preds
                else:
                    # Fallback: predict all abnormal as benign
                    final_preds[abnormal_mask] = 0

            # Handle any remaining -1 (edge case)
            final_preds = np.where(final_preds == -1, 0, final_preds)

            # Probabilities are harder in two-stage — use dummy probs
            n_test = len(test_labels)
            probs = np.zeros((n_test, 3))
            for i, p in enumerate(final_preds):
                probs[i, int(p)] = 1.0

            trial_results.append(compute_metrics(test_labels, final_preds, probs))

        results[str(k)] = aggregate_trial_results(trial_results)
        acc = results[str(k)]["accuracy"]["mean"]
        f1 = results[str(k)]["f1_macro"]["mean"]
        log.info(f"  k={k:2d}: acc={acc:.3f}, f1={f1:.3f}")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Shared stratified split (same as all other experiments)
    full_ds = BUSIDataset(BUSI_ROOT)
    train_idx, test_idx = get_train_test_indices(full_ds.labels, test_size=0.2, seed=42)

    results = {}

    log.info("Running Experiment A...")
    results["experiment_a_zero_shot_ensemble"] = run_experiment_a(train_idx, test_idx)

    log.info("Running Experiment B...")
    results["experiment_b_dual_branch_fewshot"] = run_experiment_b(train_idx, test_idx)

    log.info("Running Experiment C...")
    results["experiment_c_enhanced_fuzzy"] = run_experiment_c(train_idx, test_idx)

    log.info("Running Experiment D...")
    results["experiment_d_hierarchical"] = run_experiment_d(train_idx, test_idx)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"improved_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
