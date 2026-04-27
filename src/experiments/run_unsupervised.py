"""Experiment 9: ALPHA-style Unsupervised Adaptation of BiomedCLIP on BUSI.

No labeled data is used.  We start from zero-shot BiomedCLIP pseudo-labels and
iteratively refine them using:

  PICS  — Prototype-based Intra-Class and Cross-class Scoring (ALPHA §3.3)
          Assigns a reliability score to each pseudo-label based on:
            φ(x) = in_class_compactness(x) − cross_class_separation(x)
          Samples with high φ are selected for self-training.

  NALR  — Neighbor-Aware Label Refinement (ALPHA §3.3)
          Enforces prediction consistency with the k nearest neighbors in
          embedding space.  Assigns an adaptive weight:
            λ_i = σ(Δ_i)  where Δ_i = similarity to nearest text description

The full pipeline:
  1. Zero-shot BiomedCLIP → initial pseudo-labels
  2. Compute class prototypes from pseudo-labeled embeddings
  3. PICS: score each sample; select top-p% per class as reliable
  4. Retrieve k nearest neighbors per selected sample; compute NALR weights
  5. Train a weighted logistic regression on selected samples
  6. Repeat from step 2 for N_ROUNDS rounds
  7. Evaluate on held-out test set

Compared to:
  - Zero-shot BiomedCLIP (Experiment 1 results)
  - k=1 and k=5 supervised linear probe (Experiment 2 results)

Run:
    python src/experiments/run_unsupervised.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit as sigmoid
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data.datasets import BUSIDataset
from src.data.few_shot import get_train_test_indices
from src.evaluation.metrics import aggregate_trial_results, compute_metrics
from src.models.clip_model import BiomedCLIPZeroShot


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_ROUNDS = 3          # Self-training rounds
TOP_P = 0.5           # PICS: keep top-50% reliable pseudo-labeled samples
K_NEIGHBORS = 5       # NALR: number of nearest neighbors
N_UNSUP_RUNS = 5      # Repeat unsupervised run with different random inits


# ---------------------------------------------------------------------------
# Config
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


# ---------------------------------------------------------------------------
# PICS scoring
# ---------------------------------------------------------------------------

def compute_class_prototypes(
    embeddings: np.ndarray, pseudo_labels: np.ndarray, num_classes: int
) -> np.ndarray:
    """Compute L2-normalized class prototype from pseudo-labeled embeddings.

    Returns:
        (C, D) prototype matrix; zero vector for classes with no samples.
    """
    D = embeddings.shape[1]
    prototypes = np.zeros((num_classes, D), dtype=np.float32)
    for c in range(num_classes):
        mask = pseudo_labels == c
        if mask.sum() > 0:
            proto = embeddings[mask].mean(axis=0)
            norm = np.linalg.norm(proto)
            prototypes[c] = proto / (norm + 1e-8)
    return prototypes


def pics_scores(
    embeddings: np.ndarray,
    pseudo_labels: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    """Compute PICS reliability score for each sample.

    φ(x_i) = cos(x_i, μ_{ŷ_i})  −  max_{c ≠ ŷ_i} cos(x_i, μ_c)

    A high score means the sample is close to its own prototype and far from
    all other class prototypes — i.e., a reliable pseudo-label.

    Returns:
        (N,) float array of PICS scores (higher = more reliable).
    """
    num_classes = prototypes.shape[0]
    n = embeddings.shape[0]
    scores = np.zeros(n, dtype=np.float32)

    # Cosine similarities: embeddings (N, D) @ prototypes.T (D, C)
    # Both already L2-normalized
    sims = embeddings @ prototypes.T   # (N, C)

    for i in range(n):
        y_hat = pseudo_labels[i]
        in_class_sim = sims[i, y_hat]
        cross_class_sims = [sims[i, c] for c in range(num_classes) if c != y_hat]
        cross_class_max = max(cross_class_sims) if cross_class_sims else 0.0
        scores[i] = in_class_sim - cross_class_max

    return scores


def select_reliable_samples(
    scores: np.ndarray,
    pseudo_labels: np.ndarray,
    top_p: float = 0.5,
) -> np.ndarray:
    """Select top-p% of samples per class by PICS score.

    Returns:
        Boolean mask of shape (N,).
    """
    n = len(scores)
    selected = np.zeros(n, dtype=bool)
    num_classes = int(pseudo_labels.max()) + 1

    for c in range(num_classes):
        class_mask = pseudo_labels == c
        class_indices = np.where(class_mask)[0]
        if len(class_indices) == 0:
            continue
        class_scores = scores[class_indices]
        threshold = np.quantile(class_scores, 1.0 - top_p)
        selected[class_indices[class_scores >= threshold]] = True

    return selected


# ---------------------------------------------------------------------------
# NALR weighting
# ---------------------------------------------------------------------------

def nalr_weights(
    embeddings: np.ndarray,
    pseudo_labels: np.ndarray,
    selected_mask: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """Compute neighbor-aware adaptive weights for selected samples.

    For each selected sample i, we find its k nearest neighbors in the full
    embedding set.  The NALR weight is:

        Δ_i = (# neighbors with same pseudo-label) / k   ∈ [0, 1]
        λ_i = σ(Δ_i × scale)   where scale centres sigmoid at 0.5 agreement

    Returns:
        (N,) float array; 0 for non-selected samples.
    """
    n = len(embeddings)
    weights = np.zeros(n, dtype=np.float32)

    selected_indices = np.where(selected_mask)[0]
    if len(selected_indices) == 0:
        return weights

    # Fit kNN on full embedding set
    nn_model = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute")
    nn_model.fit(embeddings)
    _, neighbor_indices = nn_model.kneighbors(embeddings[selected_indices])
    # neighbor_indices shape: (|selected|, k+1); first column is the sample itself

    for local_i, global_i in enumerate(selected_indices):
        nbr_idx = neighbor_indices[local_i, 1:]   # exclude the sample itself
        label_i = pseudo_labels[global_i]
        # Fraction of neighbors with the same pseudo-label
        agreement = np.mean(pseudo_labels[nbr_idx] == label_i)
        # Scale sigmoid so 0.5 agreement → λ ≈ 0.5
        delta_i = agreement - 0.5
        weights[global_i] = float(sigmoid(delta_i * 6))   # ×6 for steeper slope

    return weights


# ---------------------------------------------------------------------------
# One self-training round
# ---------------------------------------------------------------------------

def self_training_round(
    train_embeddings: np.ndarray,
    pseudo_labels: np.ndarray,
    test_embeddings: np.ndarray,
    num_classes: int,
    top_p: float = TOP_P,
    k_neighbors: int = K_NEIGHBORS,
    seed: int = 0,
) -> np.ndarray:
    """One round of PICS + NALR self-training.

    Returns:
        New pseudo-labels (N_train,) for the training set.
    """
    # Compute prototypes from current pseudo-labels
    protos = compute_class_prototypes(train_embeddings, pseudo_labels, num_classes)

    # PICS: score and select reliable samples
    scores = pics_scores(train_embeddings, pseudo_labels, protos)
    selected = select_reliable_samples(scores, pseudo_labels, top_p)

    if selected.sum() < num_classes:
        # Not enough selected; skip this round
        return pseudo_labels

    # NALR: compute adaptive weights for selected samples
    weights = nalr_weights(train_embeddings, pseudo_labels, selected, k=k_neighbors)

    # Train weighted logistic regression on selected samples
    X_sel = train_embeddings[selected]
    y_sel = pseudo_labels[selected]
    w_sel = weights[selected]
    w_sel = np.maximum(w_sel, 0.1)  # floor to avoid zero-weight samples

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(X_sel, y_sel, sample_weight=w_sel)

    # Re-predict pseudo-labels on full training set
    new_pseudo = clf.predict(train_embeddings)
    return new_pseudo


# ---------------------------------------------------------------------------
# Zero-shot initial pseudo-labels
# ---------------------------------------------------------------------------

def zero_shot_pseudo_labels(
    model: BiomedCLIPZeroShot,
    dataset: BUSIDataset,
    prompt_key: str = "clinical",
    config: dict | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Get zero-shot class probabilities and pseudo-labels from BiomedCLIP."""
    if config is None:
        config = load_config()

    prompts = config["prompts"]["busi"][prompt_key]
    # Reorder to match CLASS_NAMES = ["benign", "malignant", "normal"]
    ordered_prompts = {c: prompts[c] for c in BUSIDataset.CLASS_NAMES}
    model.set_prompts(ordered_prompts)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_probs, all_labels = [], []
    for batch in loader:
        probs = model.classify(batch["image"]).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())

    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels)
    pseudo_labels = probs_arr.argmax(axis=1)
    return pseudo_labels, labels_arr


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_unsupervised_experiment(config: dict) -> dict:
    print("=" * 60)
    print("Experiment 9: ALPHA-style Unsupervised Adaptation")
    print("=" * 60)

    device = _get_device()
    busi_root = Path(config["data"]["busi_root"]).expanduser()

    model = BiomedCLIPZeroShot(device=device)

    full_ds = BUSIDataset(busi_root)
    train_idx, test_idx = get_train_test_indices(
        full_ds.labels,
        test_size=config["data"]["test_split"],
        seed=config["data"]["split_seed"],
    )

    print("Extracting all image embeddings (frozen encoder)...")
    train_ds_raw = BUSIDataset(busi_root, transform=model.preprocess, indices=train_idx)
    test_ds_raw = BUSIDataset(busi_root, transform=model.preprocess, indices=test_idx)
    train_feats, train_gt = extract_embeddings(model, train_ds_raw)
    test_feats, test_labels = extract_embeddings(model, test_ds_raw)
    num_classes = len(BUSIDataset.CLASS_NAMES)

    print(f"Train: {train_feats.shape} | Test: {test_feats.shape}")

    # ------------------------------------------------------------------ #
    # Zero-shot baseline pseudo-labels (initial state for self-training)
    # ------------------------------------------------------------------ #
    print("\nGetting zero-shot initial pseudo-labels...")
    pseudo_labels_init, _ = zero_shot_pseudo_labels(
        model, train_ds_raw, prompt_key="clinical", config=config
    )
    # Zero-shot on test set (for comparison)
    zs_probs_test = model.classify(
        torch.stack([test_ds_raw[i]["image"] for i in range(len(test_ds_raw))])
        if len(test_ds_raw) < 500
        else None
    )

    # Recompute zero-shot test predictions via batched classify
    zs_all_probs, zs_all_labels = [], []
    from torch.utils.data import DataLoader
    loader = DataLoader(test_ds_raw, batch_size=32, shuffle=False, num_workers=0)
    for batch in loader:
        p = model.classify(batch["image"]).detach().cpu().numpy()
        zs_all_probs.append(p)
        zs_all_labels.append(batch["label"].numpy())
    zs_probs_arr = np.concatenate(zs_all_probs)
    zs_preds = zs_probs_arr.argmax(axis=1)
    zs_metrics = compute_metrics(np.concatenate(zs_all_labels), zs_preds, zs_probs_arr)
    print(f"Zero-shot: Acc={zs_metrics['accuracy']:.3f} F1={zs_metrics['f1_macro']:.3f}")

    # Pseudo-label accuracy on training set (quality of initial pseudo-labels)
    init_pseudo_acc = float(np.mean(pseudo_labels_init == train_gt))
    print(f"Initial pseudo-label accuracy on train set: {init_pseudo_acc:.3f}")

    # ------------------------------------------------------------------ #
    # PICS + NALR self-training (multiple independent runs)
    # ------------------------------------------------------------------ #
    print(f"\nRunning {N_UNSUP_RUNS} independent self-training runs, "
          f"{N_ROUNDS} rounds each...")

    run_results = []
    for run_id in range(N_UNSUP_RUNS):
        pseudo_labels = pseudo_labels_init.copy()
        round_metrics = []

        for rnd in range(N_ROUNDS):
            pseudo_labels = self_training_round(
                train_feats, pseudo_labels, test_feats,
                num_classes=num_classes,
                top_p=TOP_P,
                k_neighbors=K_NEIGHBORS,
                seed=run_id * 10 + rnd,
            )

            # Pseudo-label accuracy (training set)
            pl_acc = float(np.mean(pseudo_labels == train_gt))

            # Evaluate on test set using final logistic regression
            protos = compute_class_prototypes(train_feats, pseudo_labels, num_classes)
            scores = pics_scores(train_feats, pseudo_labels, protos)
            selected = select_reliable_samples(scores, pseudo_labels, top_p=TOP_P)

            if selected.sum() >= num_classes:
                clf_eval = LogisticRegression(max_iter=1000, C=1.0, random_state=run_id)
                clf_eval.fit(train_feats[selected], pseudo_labels[selected])
                test_preds = clf_eval.predict(test_feats)
                test_probs = clf_eval.predict_proba(test_feats)
                metrics = compute_metrics(test_labels, test_preds, test_probs)
            else:
                metrics = {"accuracy": 0.0, "f1_macro": 0.0, "auc_roc": float("nan")}

            round_metrics.append({
                "round": rnd + 1,
                "pseudo_label_acc": pl_acc,
                "test_accuracy": float(metrics.get("accuracy", 0)),
                "test_f1": float(metrics.get("f1_macro", 0)),
                "test_auc": float(metrics.get("auc_roc", float("nan"))),
                "n_selected": int(selected.sum()),
            })

            print(
                f"  Run {run_id+1}/{N_UNSUP_RUNS} | Round {rnd+1}/{N_ROUNDS} | "
                f"PL-acc={pl_acc:.3f} | "
                f"Test-acc={metrics.get('accuracy', 0):.3f} | "
                f"F1={metrics.get('f1_macro', 0):.3f} | "
                f"Selected={selected.sum()}/{len(selected)}"
            )

        run_results.append(round_metrics)

    # ------------------------------------------------------------------ #
    # Aggregate across runs
    # ------------------------------------------------------------------ #
    agg_per_round = []
    for rnd in range(N_ROUNDS):
        round_vals = [r[rnd] for r in run_results]
        accs = [rv["test_accuracy"] for rv in round_vals]
        f1s = [rv["test_f1"] for rv in round_vals]
        pl_accs = [rv["pseudo_label_acc"] for rv in round_vals]
        agg_per_round.append({
            "round": rnd + 1,
            "test_accuracy_mean": float(np.mean(accs)),
            "test_accuracy_std": float(np.std(accs)),
            "test_f1_mean": float(np.mean(f1s)),
            "pseudo_label_acc_mean": float(np.mean(pl_accs)),
        })

    print("\n=== AGGREGATED RESULTS ===")
    print(f"{'Round':<8} {'Test Acc':>10} {'Test F1':>10} {'PL Acc':>10}")
    print("-" * 42)
    for r in agg_per_round:
        print(
            f"  R{r['round']:<6} "
            f"{r['test_accuracy_mean']:10.3f} "
            f"{r['test_f1_mean']:10.3f} "
            f"{r['pseudo_label_acc_mean']:10.3f}"
        )

    print(f"\nZero-shot baseline:  "
          f"Acc={zs_metrics['accuracy']:.3f} F1={zs_metrics['f1_macro']:.3f}")

    return {
        "zero_shot_baseline": {
            k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in zs_metrics.items() if k != "confusion_matrix"
        },
        "initial_pseudo_label_accuracy": float(init_pseudo_acc),
        "per_run_rounds": run_results,
        "aggregated_per_round": agg_per_round,
        "hyperparams": {
            "n_rounds": N_ROUNDS,
            "top_p": TOP_P,
            "k_neighbors": K_NEIGHBORS,
            "n_runs": N_UNSUP_RUNS,
        },
    }


def main():
    config = load_config()
    results = run_unsupervised_experiment(config)

    output_dir = PROJECT_ROOT / config["output"]["results_dir"] / "experiment_9"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"unsupervised_{timestamp}.json"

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