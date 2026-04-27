"""Mamdani Fuzzy Inference System for clinical decision support."""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# BI-RADS-like assessment categories
ASSESSMENT_CATEGORIES = {
    "likely_benign": (0.0, 0.2),
    "probably_benign": (0.2, 0.4),
    "indeterminate": (0.4, 0.6),
    "suspicious": (0.6, 0.8),
    "highly_suspicious": (0.8, 1.0),
}


def compute_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy of probability distributions.

    Args:
        probs: Array of shape (N, C) with class probabilities.

    Returns:
        Array of shape (N,) with entropy values in [0, 1].
    """
    n_classes = probs.shape[1]
    max_entropy = np.log(n_classes)

    # Clip to avoid log(0)
    p = np.clip(probs, 1e-10, 1.0)
    entropy = -np.sum(p * np.log(p), axis=1)
    return entropy / max_entropy


def build_fuzzy_system(
    use_benign: bool = True,
    use_entropy: bool = True,
    entropy_range: tuple[float, float] = (0.7, 1.0),
) -> ctrl.ControlSystem:
    """Build the Mamdani FIS for clinical suspicion scoring.

    Args:
        use_benign: Include benign confidence as an input.
        use_entropy: Include prediction entropy as an input.
        entropy_range: Observed (min, max) entropy for calibrated membership functions.

    Returns:
        A skfuzzy ControlSystem.
    """
    universe = np.linspace(0, 1, 101)

    # --- Inputs ---
    malignancy = ctrl.Antecedent(universe, "malignancy")
    malignancy["low"] = fuzz.trapmf(universe, [0, 0, 0.2, 0.4])
    malignancy["medium"] = fuzz.trimf(universe, [0.2, 0.5, 0.8])
    malignancy["high"] = fuzz.trapmf(universe, [0.6, 0.8, 1.0, 1.0])

    antecedents = [malignancy]

    if use_benign:
        benign = ctrl.Antecedent(universe, "benign")
        benign["low"] = fuzz.trapmf(universe, [0, 0, 0.2, 0.4])
        benign["medium"] = fuzz.trimf(universe, [0.2, 0.5, 0.8])
        benign["high"] = fuzz.trapmf(universe, [0.6, 0.8, 1.0, 1.0])
        antecedents.append(benign)

    if use_entropy:
        # Calibrate entropy MFs to the observed range.
        # For 3-class softmax, entropy is typically in [0.7, 1.0].
        # We spread low/medium/high across this observed range.
        lo, hi = entropy_range
        mid = (lo + hi) / 2
        q1 = lo + (hi - lo) * 0.25
        q3 = lo + (hi - lo) * 0.75

        entropy = ctrl.Antecedent(universe, "entropy")
        entropy["low"] = fuzz.trapmf(universe, [0, 0, lo, q1])
        entropy["medium"] = fuzz.trimf(universe, [lo, mid, hi])
        entropy["high"] = fuzz.trapmf(universe, [q3, hi, 1.0, 1.0])
        antecedents.append(entropy)

    # --- Output ---
    suspicion = ctrl.Consequent(universe, "suspicion")
    suspicion["likely_benign"] = fuzz.trapmf(universe, [0, 0, 0.15, 0.25])
    suspicion["probably_benign"] = fuzz.trimf(universe, [0.15, 0.3, 0.45])
    suspicion["indeterminate"] = fuzz.trimf(universe, [0.35, 0.5, 0.65])
    suspicion["suspicious"] = fuzz.trimf(universe, [0.55, 0.7, 0.85])
    suspicion["highly_suspicious"] = fuzz.trapmf(universe, [0.75, 0.85, 1.0, 1.0])

    # --- Rules ---
    rules = []

    if use_entropy and use_benign:
        rules = [
            ctrl.Rule(malignancy["high"] & entropy["low"], suspicion["highly_suspicious"]),
            ctrl.Rule(malignancy["high"] & entropy["medium"], suspicion["suspicious"]),
            ctrl.Rule(malignancy["high"] & entropy["high"], suspicion["indeterminate"]),
            ctrl.Rule(malignancy["medium"] & entropy["low"], suspicion["suspicious"]),
            ctrl.Rule(malignancy["medium"] & entropy["medium"], suspicion["indeterminate"]),
            ctrl.Rule(malignancy["medium"] & entropy["high"], suspicion["probably_benign"]),
            ctrl.Rule(malignancy["low"] & benign["high"] & entropy["low"], suspicion["likely_benign"]),
            ctrl.Rule(malignancy["low"] & entropy["medium"], suspicion["probably_benign"]),
            ctrl.Rule(malignancy["low"] & entropy["high"], suspicion["indeterminate"]),
        ]
    elif use_entropy and not use_benign:
        rules = [
            ctrl.Rule(malignancy["high"] & entropy["low"], suspicion["highly_suspicious"]),
            ctrl.Rule(malignancy["high"] & entropy["medium"], suspicion["suspicious"]),
            ctrl.Rule(malignancy["high"] & entropy["high"], suspicion["indeterminate"]),
            ctrl.Rule(malignancy["medium"] & entropy["low"], suspicion["suspicious"]),
            ctrl.Rule(malignancy["medium"] & entropy["medium"], suspicion["indeterminate"]),
            ctrl.Rule(malignancy["medium"] & entropy["high"], suspicion["probably_benign"]),
            ctrl.Rule(malignancy["low"] & entropy["low"], suspicion["likely_benign"]),
            ctrl.Rule(malignancy["low"] & entropy["medium"], suspicion["probably_benign"]),
            ctrl.Rule(malignancy["low"] & entropy["high"], suspicion["indeterminate"]),
        ]
    else:
        # Malignancy only
        rules = [
            ctrl.Rule(malignancy["high"], suspicion["highly_suspicious"]),
            ctrl.Rule(malignancy["medium"], suspicion["indeterminate"]),
            ctrl.Rule(malignancy["low"], suspicion["likely_benign"]),
        ]

    return ctrl.ControlSystem(rules)


def score_to_category(score: float) -> str:
    """Map a suspicion score to a clinical assessment category."""
    for name, (lo, hi) in ASSESSMENT_CATEGORIES.items():
        if lo <= score < hi:
            return name
    return "highly_suspicious"  # score == 1.0


class FuzzyClinicalDecision:
    """Fuzzy clinical decision support wrapper."""

    def __init__(
        self,
        use_benign: bool = True,
        use_entropy: bool = True,
        entropy_range: tuple[float, float] = (0.7, 1.0),
    ):
        self.use_benign = use_benign
        self.use_entropy = use_entropy
        self.system = build_fuzzy_system(use_benign, use_entropy, entropy_range)

    @classmethod
    def from_data(
        cls,
        probs: np.ndarray,
        use_benign: bool = True,
        use_entropy: bool = True,
    ) -> "FuzzyClinicalDecision":
        """Create a calibrated FIS from observed probability data."""
        entropy_values = compute_entropy(probs)
        entropy_range = (float(entropy_values.min()), float(entropy_values.max()))
        return cls(use_benign=use_benign, use_entropy=use_entropy, entropy_range=entropy_range)

    def predict(self, probs: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Run fuzzy inference on VLM probability outputs.

        Args:
            probs: Array of shape (N, C) with class probabilities.
                   Column order: [benign, malignant, normal] for BUSI.

        Returns:
            Tuple of (suspicion_scores, category_labels).
        """
        n_samples = probs.shape[0]
        scores = np.zeros(n_samples)
        categories = []

        entropy_values = compute_entropy(probs) if self.use_entropy else None

        for i in range(n_samples):
            sim = ctrl.ControlSystemSimulation(self.system)

            # Malignancy confidence (column 1 for BUSI class ordering)
            sim.input["malignancy"] = float(probs[i, 1])

            if self.use_benign:
                sim.input["benign"] = float(probs[i, 0])

            if self.use_entropy:
                sim.input["entropy"] = float(entropy_values[i])

            try:
                sim.compute()
                scores[i] = sim.output["suspicion"]
            except Exception:
                # If rules don't fire (edge case), default to indeterminate
                scores[i] = 0.5

            categories.append(score_to_category(scores[i]))

        return scores, categories
