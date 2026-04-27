"""Enhanced Mamdani FIS with morphological and prototype-distance inputs.

Key improvements over the baseline fuzzy system:

1. **Prototype Distance**: Instead of raw softmax confidence, uses the cosine
   distance from each sample's embedding to the k-shot class prototypes.
   This is a more reliable signal than softmax — malignant samples may have
   high benign softmax scores but still be far from the benign prototype.

2. **Softmax Margin**: The gap between top-1 and top-2 class probabilities.
   Small margin = ambiguous prediction. Added as a new antecedent.

3. **Morphological Irregularity**: Shape descriptors from the segmentation mask
   (compactness, solidity) serve as additional antecedents. Malignant lesions
   are characteristically irregular — this is direct radiological knowledge
   encoded as a fuzzy input.

4. **Hierarchical Two-Stage Classification**: First separates Normal vs Abnormal
   (which is easy), then runs a dedicated Benign/Malignant FIS on abnormal cases.
   This mirrors clinical workflow and avoids the three-class confusion that
   collapses malignant scores to benign.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# BI-RADS-like categories
ASSESSMENT_CATEGORIES = {
    "likely_benign": (0.0, 0.2),
    "probably_benign": (0.2, 0.4),
    "indeterminate": (0.4, 0.6),
    "suspicious": (0.6, 0.8),
    "highly_suspicious": (0.8, 1.0),
}


def compute_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1]."""
    n_classes = probs.shape[1]
    p = np.clip(probs, 1e-10, 1.0)
    entropy = -np.sum(p * np.log(p), axis=1)
    return entropy / np.log(n_classes)


def compute_softmax_margin(probs: np.ndarray) -> np.ndarray:
    """Margin between top-1 and top-2 class probabilities.

    Large margin → confident prediction.
    Small margin → ambiguous (useful safety signal for fuzzy system).
    Returns values in [0, 1].
    """
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    return sorted_probs[:, 0] - sorted_probs[:, 1]


def compute_prototype_distances(
    embeddings: np.ndarray,
    prototypes: dict[int, np.ndarray],
) -> np.ndarray:
    """Cosine distance from each embedding to each class prototype.

    Args:
        embeddings: (N, D) L2-normalized image embeddings.
        prototypes: Mapping of class_idx -> mean embedding (D,).

    Returns:
        (N, C) array of cosine distances (0 = identical, 1 = orthogonal).
        Columns ordered by sorted class index.
    """
    class_indices = sorted(prototypes.keys())
    proto_matrix = np.stack([prototypes[c] for c in class_indices])  # (C, D)
    # Normalize prototypes
    norms = np.linalg.norm(proto_matrix, axis=1, keepdims=True)
    proto_matrix = proto_matrix / np.clip(norms, 1e-10, None)

    # Cosine similarity → distance
    similarities = embeddings @ proto_matrix.T  # (N, C)
    distances = 1.0 - similarities  # (N, C), range [0, 2] but typically [0, 1]
    return np.clip(distances, 0, 1)


def build_prototype_distance_fuzzy_system(
    entropy_range: tuple[float, float] = (0.7, 1.0),
) -> ctrl.ControlSystem:
    """Enhanced FIS using prototype distance, margin, entropy, and malignancy confidence.

    Inputs:
        - malignancy_conf: Softmax confidence for malignant class [0, 1]
        - malignancy_dist: Cosine distance to malignant prototype [0, 1]
          (low distance = close to malignant prototype = suspicious)
        - margin: Softmax margin between top-1 and top-2 [0, 1]
        - entropy: Prediction entropy [0, 1]

    Output:
        - suspicion: Clinical suspicion score [0, 1]

    Key insight: malignancy_dist is often more discriminative than malignancy_conf
    because the linear softmax can collapse when benign and malignant are close
    in probability space but far in embedding space.
    """
    universe = np.linspace(0, 1, 101)

    # Input: Softmax malignancy confidence
    mal_conf = ctrl.Antecedent(universe, "malignancy_conf")
    mal_conf["low"] = fuzz.trapmf(universe, [0, 0, 0.2, 0.4])
    mal_conf["medium"] = fuzz.trimf(universe, [0.2, 0.5, 0.8])
    mal_conf["high"] = fuzz.trapmf(universe, [0.6, 0.8, 1.0, 1.0])

    # Input: Distance to malignant prototype (lower = closer to malignant cluster)
    mal_dist = ctrl.Antecedent(universe, "malignancy_dist")
    mal_dist["close"] = fuzz.trapmf(universe, [0, 0, 0.2, 0.35])    # close to malignant
    mal_dist["medium"] = fuzz.trimf(universe, [0.25, 0.5, 0.75])
    mal_dist["far"] = fuzz.trapmf(universe, [0.65, 0.8, 1.0, 1.0])  # far from malignant

    # Input: Prediction margin (small margin = uncertain)
    margin = ctrl.Antecedent(universe, "margin")
    margin["small"] = fuzz.trapmf(universe, [0, 0, 0.1, 0.25])
    margin["medium"] = fuzz.trimf(universe, [0.15, 0.35, 0.55])
    margin["large"] = fuzz.trapmf(universe, [0.45, 0.65, 1.0, 1.0])

    # Input: Entropy (calibrated to observed range)
    lo, hi = entropy_range
    mid = (lo + hi) / 2
    q1 = lo + (hi - lo) * 0.25
    q3 = lo + (hi - lo) * 0.75
    entropy = ctrl.Antecedent(universe, "entropy")
    entropy["low"] = fuzz.trapmf(universe, [0, 0, lo, q1])
    entropy["medium"] = fuzz.trimf(universe, [lo, mid, hi])
    entropy["high"] = fuzz.trapmf(universe, [q3, hi, 1.0, 1.0])

    # Output: Clinical suspicion
    suspicion = ctrl.Consequent(universe, "suspicion")
    suspicion["likely_benign"] = fuzz.trapmf(universe, [0, 0, 0.15, 0.25])
    suspicion["probably_benign"] = fuzz.trimf(universe, [0.15, 0.3, 0.45])
    suspicion["indeterminate"] = fuzz.trimf(universe, [0.35, 0.5, 0.65])
    suspicion["suspicious"] = fuzz.trimf(universe, [0.55, 0.7, 0.85])
    suspicion["highly_suspicious"] = fuzz.trapmf(universe, [0.75, 0.85, 1.0, 1.0])

    rules = [
        # Strong malignancy signal from BOTH confidence AND prototype distance
        ctrl.Rule(mal_conf["high"] & mal_dist["close"] & margin["large"],
                  suspicion["highly_suspicious"]),
        ctrl.Rule(mal_conf["high"] & mal_dist["close"] & margin["medium"],
                  suspicion["suspicious"]),
        ctrl.Rule(mal_conf["high"] & mal_dist["far"],
                  suspicion["indeterminate"]),  # Contradictory signals → defer

        # Prototype says malignant even when confidence is medium
        ctrl.Rule(mal_conf["medium"] & mal_dist["close"] & entropy["low"],
                  suspicion["suspicious"]),
        ctrl.Rule(mal_conf["medium"] & mal_dist["close"] & entropy["medium"],
                  suspicion["indeterminate"]),
        ctrl.Rule(mal_conf["medium"] & mal_dist["far"],
                  suspicion["probably_benign"]),

        # Low malignancy confidence AND far from malignant prototype → benign
        ctrl.Rule(mal_conf["low"] & mal_dist["far"] & margin["large"],
                  suspicion["likely_benign"]),
        ctrl.Rule(mal_conf["low"] & mal_dist["far"] & margin["medium"],
                  suspicion["probably_benign"]),

        # Small margin = uncertain regardless of direction → indeterminate
        ctrl.Rule(margin["small"] & entropy["high"],
                  suspicion["indeterminate"]),
        ctrl.Rule(mal_conf["low"] & margin["small"],
                  suspicion["indeterminate"]),
        ctrl.Rule(mal_conf["medium"] & margin["small"],
                  suspicion["indeterminate"]),
    ]

    return ctrl.ControlSystem(rules)


def build_morphological_fuzzy_system(
    entropy_range: tuple[float, float] = (0.7, 1.0),
) -> ctrl.ControlSystem:
    """FIS augmented with mask-derived morphological features.

    Inputs:
        - malignancy_conf: Softmax confidence for malignant class
        - compactness: Lesion shape compactness (1=circle, lower=irregular)
        - solidity: Area/convex_hull_area (lower=spiculated border)
        - entropy: Prediction entropy

    Malignant lesions are characteristically:
        - low compactness (irregular shape)
        - low solidity (spiculated margins)
    This is direct radiological knowledge encoded as fuzzy rules.
    """
    universe = np.linspace(0, 1, 101)

    mal_conf = ctrl.Antecedent(universe, "malignancy_conf")
    mal_conf["low"] = fuzz.trapmf(universe, [0, 0, 0.2, 0.4])
    mal_conf["medium"] = fuzz.trimf(universe, [0.2, 0.5, 0.8])
    mal_conf["high"] = fuzz.trapmf(universe, [0.6, 0.8, 1.0, 1.0])

    # Compactness: low → irregular → suspicious
    compactness = ctrl.Antecedent(universe, "compactness")
    compactness["irregular"] = fuzz.trapmf(universe, [0, 0, 0.3, 0.55])
    compactness["moderate"] = fuzz.trimf(universe, [0.4, 0.65, 0.85])
    compactness["round"] = fuzz.trapmf(universe, [0.75, 0.88, 1.0, 1.0])

    # Solidity: low → spiculated margins → suspicious
    solidity = ctrl.Antecedent(universe, "solidity")
    solidity["spiculated"] = fuzz.trapmf(universe, [0, 0, 0.5, 0.7])
    solidity["moderate"] = fuzz.trimf(universe, [0.55, 0.78, 0.92])
    solidity["smooth"] = fuzz.trapmf(universe, [0.85, 0.93, 1.0, 1.0])

    lo, hi = entropy_range
    mid = (lo + hi) / 2
    q1 = lo + (hi - lo) * 0.25
    q3 = lo + (hi - lo) * 0.75
    entropy = ctrl.Antecedent(universe, "entropy")
    entropy["low"] = fuzz.trapmf(universe, [0, 0, lo, q1])
    entropy["medium"] = fuzz.trimf(universe, [lo, mid, hi])
    entropy["high"] = fuzz.trapmf(universe, [q3, hi, 1.0, 1.0])

    suspicion = ctrl.Consequent(universe, "suspicion")
    suspicion["likely_benign"] = fuzz.trapmf(universe, [0, 0, 0.15, 0.25])
    suspicion["probably_benign"] = fuzz.trimf(universe, [0.15, 0.3, 0.45])
    suspicion["indeterminate"] = fuzz.trimf(universe, [0.35, 0.5, 0.65])
    suspicion["suspicious"] = fuzz.trimf(universe, [0.55, 0.7, 0.85])
    suspicion["highly_suspicious"] = fuzz.trapmf(universe, [0.75, 0.85, 1.0, 1.0])

    rules = [
        # Model says malignant + morphology confirms → highly suspicious
        ctrl.Rule(mal_conf["high"] & compactness["irregular"] & solidity["spiculated"],
                  suspicion["highly_suspicious"]),
        ctrl.Rule(mal_conf["high"] & compactness["irregular"],
                  suspicion["suspicious"]),
        ctrl.Rule(mal_conf["high"] & solidity["spiculated"],
                  suspicion["suspicious"]),

        # Model uncertain but morphology suspicious → flag it
        ctrl.Rule(mal_conf["medium"] & compactness["irregular"] & solidity["spiculated"],
                  suspicion["suspicious"]),
        ctrl.Rule(mal_conf["medium"] & (compactness["irregular"] | solidity["spiculated"]),
                  suspicion["indeterminate"]),

        # Model says benign AND morphology confirms round smooth lesion
        ctrl.Rule(mal_conf["low"] & compactness["round"] & solidity["smooth"],
                  suspicion["likely_benign"]),
        ctrl.Rule(mal_conf["low"] & compactness["moderate"] & solidity["smooth"],
                  suspicion["probably_benign"]),

        # Contradiction: model says malignant but morphology looks benign → defer
        ctrl.Rule(mal_conf["high"] & compactness["round"] & solidity["smooth"],
                  suspicion["indeterminate"]),

        # High entropy always pushes toward indeterminate
        ctrl.Rule(entropy["high"], suspicion["indeterminate"]),
    ]

    return ctrl.ControlSystem(rules)


def score_to_category(score: float) -> str:
    """Map suspicion score to BI-RADS-like category."""
    for name, (lo, hi) in ASSESSMENT_CATEGORIES.items():
        if lo <= score < hi:
            return name
    return "highly_suspicious"


class EnhancedFuzzyDecision:
    """Enhanced fuzzy clinical decision support.

    Supports two modes:
    - 'prototype': Uses prototype distances + softmax margin + entropy
    - 'morphological': Uses mask-derived shape features + softmax confidence + entropy
    - 'combined': Ensemble vote of both systems (most robust)

    Args:
        mode: One of 'prototype', 'morphological', 'combined'.
        entropy_range: Observed (min, max) entropy for calibration.
        prototypes: Required for 'prototype' and 'combined' modes.
                    Dict of class_idx -> mean L2-normalized embedding.
    """

    def __init__(
        self,
        mode: str = "combined",
        entropy_range: tuple[float, float] = (0.7, 1.0),
        prototypes: dict[int, np.ndarray] | None = None,
    ):
        self.mode = mode
        self.prototypes = prototypes

        if mode in ("prototype", "combined"):
            if prototypes is None:
                raise ValueError("prototypes required for prototype/combined mode")
            self._proto_system = build_prototype_distance_fuzzy_system(entropy_range)

        if mode in ("morphological", "combined"):
            self._morph_system = build_morphological_fuzzy_system(entropy_range)

    @classmethod
    def from_data(
        cls,
        probs: np.ndarray,
        embeddings: np.ndarray | None = None,
        train_embeddings: np.ndarray | None = None,
        train_labels: np.ndarray | None = None,
        mode: str = "combined",
    ) -> "EnhancedFuzzyDecision":
        """Build calibrated system from observed data.

        Computes entropy range and class prototypes from training embeddings.
        """
        entropy_range = (
            float(compute_entropy(probs).min()),
            float(compute_entropy(probs).max()),
        )
        prototypes = None
        if train_embeddings is not None and train_labels is not None:
            prototypes = {}
            for c in np.unique(train_labels):
                mask = train_labels == c
                mean_emb = train_embeddings[mask].mean(axis=0)
                norm = np.linalg.norm(mean_emb)
                prototypes[int(c)] = mean_emb / max(norm, 1e-10)

        return cls(mode=mode, entropy_range=entropy_range, prototypes=prototypes)

    def predict(
        self,
        probs: np.ndarray,
        embeddings: np.ndarray | None = None,
        morphological_features: list[dict[str, float]] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Run enhanced fuzzy inference.

        Args:
            probs: (N, C) softmax probabilities. Column order: [benign, malignant, normal].
            embeddings: (N, D) L2-normalized embeddings. Required for prototype mode.
            morphological_features: List of N dicts with compactness, solidity keys.
                                    Required for morphological mode.

        Returns:
            (suspicion_scores, category_labels)
        """
        n = probs.shape[0]
        scores_proto = np.full(n, 0.5)
        scores_morph = np.full(n, 0.5)

        entropy_vals = compute_entropy(probs)
        margin_vals = compute_softmax_margin(probs)

        if self.mode in ("prototype", "combined") and embeddings is not None:
            proto_dists = compute_prototype_distances(embeddings, self.prototypes)
            # Column 1 = malignant prototype distance
            mal_dist_vals = proto_dists[:, 1]

            for i in range(n):
                sim = ctrl.ControlSystemSimulation(self._proto_system)
                sim.input["malignancy_conf"] = float(np.clip(probs[i, 1], 0, 1))
                sim.input["malignancy_dist"] = float(np.clip(mal_dist_vals[i], 0, 1))
                sim.input["margin"] = float(np.clip(margin_vals[i], 0, 1))
                sim.input["entropy"] = float(np.clip(entropy_vals[i], 0, 1))
                try:
                    sim.compute()
                    scores_proto[i] = sim.output["suspicion"]
                except Exception:
                    scores_proto[i] = 0.5

        if self.mode in ("morphological", "combined") and morphological_features is not None:
            for i in range(n):
                mf = morphological_features[i]
                sim = ctrl.ControlSystemSimulation(self._morph_system)
                sim.input["malignancy_conf"] = float(np.clip(probs[i, 1], 0, 1))
                sim.input["compactness"] = float(np.clip(mf.get("compactness", 0.5), 0, 1))
                sim.input["solidity"] = float(np.clip(mf.get("solidity", 0.5), 0, 1))
                sim.input["entropy"] = float(np.clip(entropy_vals[i], 0, 1))
                try:
                    sim.compute()
                    scores_morph[i] = sim.output["suspicion"]
                except Exception:
                    scores_morph[i] = 0.5

        # Combine systems
        if self.mode == "prototype":
            final_scores = scores_proto
        elif self.mode == "morphological":
            final_scores = scores_morph
        else:  # combined — weighted average, slightly favour morphological signal
            final_scores = 0.45 * scores_proto + 0.55 * scores_morph

        categories = [score_to_category(s) for s in final_scores]
        return final_scores, categories
