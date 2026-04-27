"""
Compare Experiment 2 (Few-Shot Classification) vs Experiment 5 (Grad-CAM Interpretability).

Experiment 2: Few-shot linear probe classification across models
  - Models: clip_probe, biomedclip_probe, resnet_scratch, resnet_pretrained
  - Metrics: accuracy, f1_macro, auc_roc at {1,5,10,20,50}-shot

Experiment 5: Grad-CAM localization quality
  - Models: biomedclip, resnet
  - Metrics: mean_iou, mean_dice, pointing_game_acc (10 seeds)
"""

import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "comparison_e2_e5"
OUT_DIR.mkdir(exist_ok=True)

# ── Load data ───────────────────────────────────────────────────────────────

with open(RESULTS / "experiment_2" / "few_shot_20260323_141818.json") as f:
    e2 = json.load(f)

with open(RESULTS / "experiment_5" / "gradcam_20260420_080258.json") as f:
    e5 = json.load(f)

# ── Parse E2 ────────────────────────────────────────────────────────────────

shots = [1, 5, 10, 20, 50]
e2_models = list(e2.keys())
e2_acc = {m: [e2[m][str(s)]["aggregated"]["accuracy"]["mean"] for s in shots] for m in e2_models}
e2_f1 = {m: [e2[m][str(s)]["aggregated"]["f1_macro"]["mean"] for s in shots] for m in e2_models}
e2_auc = {m: [e2[m][str(s)]["aggregated"]["auc_roc"]["mean"] for s in shots] for m in e2_models}

# ── Parse E5 ────────────────────────────────────────────────────────────────

e5_agg = e5["aggregated"]
e5_models = list(e5_agg.keys())

e5_iou = {m: e5_agg[m]["mean_iou"] for m in e5_models}
e5_dice = {m: e5_agg[m]["mean_dice"] for m in e5_models}
e5_pg = {m: e5_agg[m]["pointing_game_acc"] for m in e5_models}
e5_iou_std = {m: e5_agg[m]["std_iou"] for m in e5_models}

# Per-seed data for box plots
e5_per_seed_iou = {}
for m in e5_models:
    e5_per_seed_iou[m] = [seed[m]["mean_iou"] for seed in e5["per_seed"]]

# ── Nicer names ─────────────────────────────────────────────────────────────

NICE = {
    "clip_probe": "CLIP Probe",
    "biomedclip_probe": "BiomedCLIP Probe",
    "resnet_scratch": "ResNet (scratch)",
    "resnet_pretrained": "ResNet (pretrained)",
    "biomedclip": "BiomedCLIP",
    "resnet": "ResNet",
}

COLORS = {
    "clip_probe": "#1f77b4",
    "biomedclip_probe": "#2ca02c",
    "resnet_scratch": "#ff7f0e",
    "resnet_pretrained": "#d62728",
    "biomedclip": "#2ca02c",
    "resnet": "#d62728",
}

# ── Figure 1: E2 few-shot learning curves (accuracy & F1) ──────────────────

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for m in e2_models:
    axes[0].plot(shots, e2_acc[m], "o-", label=NICE[m], color=COLORS[m])
axes[0].set_xlabel("Shots per class")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("E2: Few-Shot Accuracy")
axes[0].legend(fontsize=8)
axes[0].set_xticks(shots)
axes[0].grid(alpha=0.3)

for m in e2_models:
    axes[1].plot(shots, e2_f1[m], "s-", label=NICE[m], color=COLORS[m])
axes[1].set_xlabel("Shots per class")
axes[1].set_ylabel("F1 (macro)")
axes[1].set_title("E2: Few-Shot F1 Macro")
axes[1].legend(fontsize=8)
axes[1].set_xticks(shots)
axes[1].grid(alpha=0.3)

for m in e2_models:
    axes[2].plot(shots, e2_auc[m], "^-", label=NICE[m], color=COLORS[m])
axes[2].set_xlabel("Shots per class")
axes[2].set_ylabel("AUC-ROC")
axes[2].set_title("E2: Few-Shot AUC-ROC")
axes[2].legend(fontsize=8)
axes[2].set_xticks(shots)
axes[2].grid(alpha=0.3)

fig.suptitle("Experiment 2 — Few-Shot Classification Performance", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "e2_fewshot_curves.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT_DIR / "e2_fewshot_curves.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 2: E5 Grad-CAM localization metrics ─────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# Bar: IoU
models_sorted = ["biomedclip", "resnet"]
x = np.arange(len(models_sorted))
bars = axes[0].bar(x, [e5_iou[m] for m in models_sorted],
                   yerr=[e5_iou_std[m] for m in models_sorted],
                   color=[COLORS[m] for m in models_sorted], capsize=5, width=0.5)
axes[0].set_xticks(x)
axes[0].set_xticklabels([NICE[m] for m in models_sorted])
axes[0].set_ylabel("Mean IoU")
axes[0].set_title("E5: Grad-CAM Mean IoU")
axes[0].grid(axis="y", alpha=0.3)

# Bar: Dice
bars = axes[1].bar(x, [e5_dice[m] for m in models_sorted],
                   color=[COLORS[m] for m in models_sorted], width=0.5)
axes[1].set_xticks(x)
axes[1].set_xticklabels([NICE[m] for m in models_sorted])
axes[1].set_ylabel("Mean Dice")
axes[1].set_title("E5: Grad-CAM Mean Dice")
axes[1].grid(axis="y", alpha=0.3)

# Bar: Pointing Game Accuracy
bars = axes[2].bar(x, [e5_pg[m] for m in models_sorted],
                   color=[COLORS[m] for m in models_sorted], width=0.5)
axes[2].set_xticks(x)
axes[2].set_xticklabels([NICE[m] for m in models_sorted])
axes[2].set_ylabel("Pointing Game Accuracy")
axes[2].set_title("E5: Grad-CAM Pointing Game")
axes[2].grid(axis="y", alpha=0.3)

fig.suptitle("Experiment 5 — Grad-CAM Localization Quality", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "e5_gradcam_metrics.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT_DIR / "e5_gradcam_metrics.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 3: Cross-experiment comparison ───────────────────────────────────
# Classification accuracy (E2 @ 50-shot) vs Localization quality (E5)
# Shared models: biomedclip and resnet

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Map E2 model names to E5 model names
shared = [("biomedclip_probe", "biomedclip"), ("resnet_pretrained", "resnet")]

# Panel A: Grouped bar — classification vs localization
bar_w = 0.3
x = np.arange(len(shared))

acc_50 = [e2_acc[e2m][-1] for e2m, _ in shared]  # 50-shot accuracy
iou_vals = [e5_iou[e5m] for _, e5m in shared]
pg_vals = [e5_pg[e5m] for _, e5m in shared]

axes[0].bar(x - bar_w, acc_50, bar_w, label="Classification Acc (50-shot)", color="#4c72b0")
axes[0].bar(x, pg_vals, bar_w, label="Pointing Game Acc", color="#55a868")
axes[0].set_xticks(x)
axes[0].set_xticklabels(["BiomedCLIP", "ResNet"])
axes[0].set_ylabel("Score")
axes[0].set_title("Classification vs Localization Accuracy")
axes[0].legend(fontsize=9)
axes[0].grid(axis="y", alpha=0.3)
axes[0].set_ylim(0, 1)

# Panel B: Scatter — accuracy vs IoU trade-off
for e2m, e5m in shared:
    axes[1].scatter(e2_acc[e2m][-1], e5_iou[e5m] * 100,
                    s=120, color=COLORS[e5m], zorder=5)
    axes[1].annotate(NICE[e5m], (e2_acc[e2m][-1], e5_iou[e5m] * 100),
                     textcoords="offset points", xytext=(10, 5), fontsize=10)

axes[1].set_xlabel("Classification Accuracy (50-shot)")
axes[1].set_ylabel("Mean IoU (%)")
axes[1].set_title("Accuracy vs Localization Trade-off")
axes[1].grid(alpha=0.3)

fig.suptitle("Experiment 2 vs 5 — Classification Accuracy vs Interpretability", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "e2_vs_e5_comparison.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT_DIR / "e2_vs_e5_comparison.pdf", bbox_inches="tight")
plt.close(fig)

# ── Figure 4: Box plot of IoU distribution across seeds ─────────────────────

fig, ax = plt.subplots(figsize=(6, 5))
data = [e5_per_seed_iou[m] for m in models_sorted]
bp = ax.boxplot(data, labels=[NICE[m] for m in models_sorted], patch_artist=True)
for patch, m in zip(bp["boxes"], models_sorted):
    patch.set_facecolor(COLORS[m])
    patch.set_alpha(0.6)
ax.set_ylabel("Mean IoU")
ax.set_title("E5: IoU Distribution Across Seeds")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "e5_iou_boxplot.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT_DIR / "e5_iou_boxplot.pdf", bbox_inches="tight")
plt.close(fig)

print("All figures saved to:", OUT_DIR)
print("\nFiles generated:")
for f in sorted(OUT_DIR.iterdir()):
    print(f"  {f.name}")
