"""Generate visualizations for Experiment 1 results."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets import BUSIDataset
from src.evaluation.visualization import (
    plot_confusion_matrices,
    plot_per_class_recall,
    plot_zero_shot_comparison,
)


def main():
    results_dir = PROJECT_ROOT / "results" / "experiment_1"

    # Load most recent results
    result_files = sorted(results_dir.glob("zero_shot_*.json"))
    if not result_files:
        print("No results found. Run run_zero_shot.py first.")
        return

    with open(result_files[-1]) as f:
        results = json.load(f)

    figures_dir = results_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    class_names = BUSIDataset.CLASS_NAMES

    # Generate all figures
    plot_zero_shot_comparison(results, figures_dir / "zero_shot_comparison.pdf")
    plot_zero_shot_comparison(results, figures_dir / "zero_shot_comparison.png")

    plot_confusion_matrices(results, class_names, figures_dir / "confusion_matrices.pdf")
    plot_confusion_matrices(results, class_names, figures_dir / "confusion_matrices.png")

    plot_per_class_recall(results, class_names, figures_dir / "per_class_recall.pdf")
    plot_per_class_recall(results, class_names, figures_dir / "per_class_recall.png")

    # Print detailed analysis
    print("\n" + "=" * 60)
    print("DETAILED ANALYSIS")
    print("=" * 60)

    for model in results:
        for pt in results[model]:
            cm = results[model][pt]["confusion_matrix"]
            total = sum(sum(row) for row in cm)
            print(f"\n{model.upper()} — {pt.capitalize()}")
            print(f"  Confusion matrix (rows=true, cols=pred):")
            print(f"  {'':>12} {'Benign':>8} {'Malig.':>8} {'Normal':>8}")
            for i, cls in enumerate(class_names):
                row = cm[i]
                recall = row[i] / sum(row) if sum(row) > 0 else 0
                print(f"  {cls:>12} {row[0]:8d} {row[1]:8d} {row[2]:8d}  (recall: {recall:.2f})")

            # Per-class precision
            precisions = []
            for j in range(len(class_names)):
                col_sum = sum(cm[i][j] for i in range(len(class_names)))
                prec = cm[j][j] / col_sum if col_sum > 0 else 0
                precisions.append(prec)
            print(f"  {'Precision':>12} {precisions[0]:8.2f} {precisions[1]:8.2f} {precisions[2]:8.2f}")


if __name__ == "__main__":
    main()
