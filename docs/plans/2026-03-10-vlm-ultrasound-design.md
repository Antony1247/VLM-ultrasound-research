# VLM for Ultrasound Image Diagnosis — Implementation Design

**Date:** 2026-03-10
**Project:** 49275 Neural Networks and Fuzzy Logic — Autumn 2026
**Target:** IEEE publication quality research article

## 1. Architecture Overview

The system has four layers:

### 1.1 Data Layer
Unified loaders for three datasets:
- **BUSI** — 3-class (normal, benign, malignant) with segmentation masks
- **TN3K** — thyroid nodule segmentation with masks
- **Thyroid Cancer** — binary (benign, malignant)

Few-shot sampling: k in {1, 5, 10, 20, 50}, 10 trials with fixed seeds (0-9). Images resized and normalized to match each VLM's expected input. Masks loaded separately for localization evaluation.

### 1.2 Model Layer
Six model configurations sharing a common interface (`encode_image`, `encode_text`, `classify`):

| # | Model | Type | Training |
|---|-------|------|----------|
| 1 | CLIP | Zero-shot | None |
| 2 | BiomedCLIP | Zero-shot | None |
| 3 | CLIP | Linear probe | Few-shot |
| 4 | BiomedCLIP | Linear probe | Few-shot |
| 5 | ResNet-50 (scratch) | CNN | Few-shot |
| 6 | ResNet-50 (ImageNet) | CNN fine-tune | Few-shot |

Zero-shot models use text prompt similarity. Linear probe models freeze the vision encoder and train a lightweight classifier on top. ResNet baselines use standard softmax classification.

### 1.3 Fuzzy Decision Layer
Takes VLM output probabilities + image quality features (contrast ratio, signal-to-noise estimate) as inputs. A Mamdani-type fuzzy inference system with hand-designed membership functions and rule base outputs clinical linguistic labels:
- "highly suspicious"
- "probably malignant"
- "indeterminate"
- "probably benign"
- "likely benign"

Rules derived from BI-RADS assessment categories (BI-RADS 1-5 mapping).

Ablation: with/without image quality features as fuzzy inputs.

### 1.4 Evaluation Layer
- **Classification:** accuracy, F1 (macro/weighted), AUC-ROC per class, confusion matrices
- **Localization:** Grad-CAM attention maps overlaid on images, IoU computed against ground-truth masks
- **Statistical:** all metrics reported as mean +/- 95% CI across 10 trials

## 2. Text Prompt Design

Three prompt categories for ablation study:

### 2.1 Simple
Generic labels used directly:
- `"normal"`
- `"benign"`
- `"malignant"`

### 2.2 Descriptive
Natural language descriptions:
- `"a breast ultrasound image showing normal tissue with no abnormalities"`
- `"a breast ultrasound image showing a benign lesion"`
- `"a breast ultrasound image showing a malignant tumor"`

### 2.3 Clinical (BI-RADS informed)
Radiological terminology pulled from the BUSI paper and BI-RADS descriptors:
- Normal: `"breast ultrasound demonstrating homogeneous fat lobules and normal fibroglandular tissue with no focal lesions"`
- Benign: `"breast ultrasound showing a well-circumscribed oval homogeneous hypoechoic mass with parallel orientation consistent with a benign fibroadenoma"`
- Malignant: `"breast ultrasound demonstrating an irregular hypoechoic mass with angular margins spiculation and posterior acoustic shadowing suggestive of malignancy"`

Equivalent clinical prompts will be designed for thyroid datasets using TI-RADS terminology.

## 3. Experiment Pipeline

Experiments run in sequence, each building on the previous.

### Experiment 1 — Zero-shot baselines (Week 1)
- Run CLIP and BiomedCLIP on full BUSI test set
- All three prompt categories (simple, descriptive, clinical)
- Output: 2x3 results matrix (2 models x 3 prompt types)
- Determines best prompt style before investing in fine-tuning
- No training required — fast to execute

### Experiment 2 — Few-shot linear probes (Week 2-3)
- Freeze CLIP/BiomedCLIP vision encoders, extract embeddings
- Train linear classifier (logistic regression) on k-shot subsets
- Simultaneously train ResNet-50 baselines on same k-shot subsets
- 4 models x 5 k-values x 10 trials = 200 training runs
- Linear probes train in seconds, ResNet in minutes per run
- Output: data efficiency curves, comparison table

### Experiment 3 — Fuzzy decision system (Week 3-4)
- Wire best VLM outputs into Mamdani fuzzy inference system
- Evaluate fuzzy clinical labels against ground truth
- Compare against raw argmax predictions, especially on ambiguous cases
- Ablation: with/without image quality features as fuzzy inputs
- Output: fuzzy system block diagram, decision examples, accuracy comparison

### Experiment 4 — Localization (Week 4)
- Generate Grad-CAM maps from best-performing model
- Compute IoU against BUSI segmentation masks
- Output: qualitative figure (attention overlays for correct/incorrect predictions), IoU statistics

### Experiment 5 — Cross-dataset transfer (Week 5)
- Take best BUSI-trained model (binary: benign/malignant)
- Evaluate on Thyroid Cancer dataset with no retraining (zero-shot transfer)
- Then evaluate with k-shot adaptation on thyroid data
- Output: transfer performance table, data efficiency curve on new domain

## 4. File Structure

```
project/
├── CLAUDE.md
├── pyproject.toml
├── docs/plans/
│   └── 2026-03-10-vlm-ultrasound-design.md
├── src/
│   ├── data/
│   │   ├── datasets.py         # BUSIDataset, TN3KDataset, ThyroidCancerDataset
│   │   ├── few_shot.py         # k-shot sampler with fixed seeds
│   │   └── transforms.py      # preprocessing per model type
│   ├── models/
│   │   ├── base.py             # abstract interface
│   │   ├── clip_model.py       # CLIP zero-shot + linear probe
│   │   ├── biomedclip_model.py # BiomedCLIP zero-shot + linear probe
│   │   └── resnet_model.py     # ResNet-50 baseline (scratch + pretrained)
│   ├── fuzzy/
│   │   ├── inference.py        # Mamdani FIS: membership functions, rules
│   │   └── features.py        # image quality feature extraction
│   ├── evaluation/
│   │   ├── metrics.py          # accuracy, F1, AUC, CI computation
│   │   ├── localization.py     # Grad-CAM generation, IoU against masks
│   │   └── visualization.py   # publication-quality plots and figures
│   └── experiments/
│       ├── run_zero_shot.py    # Experiment 1
│       ├── run_few_shot.py     # Experiment 2
│       ├── run_fuzzy.py        # Experiment 3
│       ├── run_localization.py # Experiment 4
│       └── run_transfer.py     # Experiment 5
├── configs/
│   └── default.yaml            # all hyperparameters
├── results/                    # gitignored experiment outputs
└── paper/                      # IEEE LaTeX template
```

## 5. Tech Stack

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Framework | PyTorch + MPS | BiomedCLIP/open_clip work out of the box; MPS gives GPU acceleration on M4 |
| Fallback | MLX | Only if MPS performance is insufficient |
| VLM library | open_clip_torch | Provides CLIP and BiomedCLIP under one API |
| CNN baseline | torchvision | ResNet-50 with pretrained weights |
| Linear probe | scikit-learn | LogisticRegression on frozen embeddings |
| Fuzzy logic | scikit-fuzzy | Mamdani FIS implementation |
| Figures | matplotlib + seaborn | Publication-quality with custom styling |
| Config | PyYAML | Single config file for all experiments |

## 6. Key Design Decisions

### 6.1 Classification framing
- **BUSI:** 3-class (normal / benign / malignant) for standalone experiments
- **Cross-dataset:** binary (benign / malignant) to align BUSI with thyroid datasets

### 6.2 Few-shot protocol
- k in {1, 5, 10, 20, 50} samples per class
- 10 trials per k-value with fixed seeds (0-9)
- Report mean +/- 95% confidence interval
- Same k-shot subsets used across all models for fair comparison

### 6.3 Fuzzy system design
- Mamdani-type inference (interpretable IF-THEN rules)
- Inputs: VLM class probabilities, image contrast ratio, SNR estimate
- Output: clinical assessment category (maps to BI-RADS 1-5)
- Hand-designed membership functions and rules (not learned) — keeps it interpretable and avoids needing extra training data

### 6.4 Evaluation protocol
- Train/test split: 80/20 stratified on BUSI
- Few-shot samples drawn from training set only
- Test set fixed across all experiments
- TN3K uses its provided train/test split
- Thyroid Cancer: 80/20 stratified split with fixed seed

## 7. Timeline

| Week | Milestone | Deliverables |
|------|-----------|-------------|
| 1 | Project setup + Experiment 1 | Scaffolding, data loaders, zero-shot results, prompt ablation |
| 2 | Experiment 2 (start) + **Seminar 1** | Linear probes running, preliminary few-shot curves, methodology diagram |
| 3 | Experiment 2 (complete) + Experiment 3 | All baselines done, fuzzy system integrated, start paper draft |
| 4 | Experiment 4 | Grad-CAM localization, IoU results, Methods section drafted |
| 5 | Experiment 5 | Cross-dataset transfer results, Results section drafted |
| 6 | **Seminar 2** | Full pipeline, all figures, comparison tables, Discussion drafted |
| 7 | Paper polish | Abstract, Conclusion, references, internal review |
| 8 | **Paper submission** | Final IEEE-format article |

### Risk mitigation
- Week 1 targets zero-shot results (no training needed) — guarantees something to show at Seminar 1
- ResNet baselines are independent of VLM work — can run in parallel
- Fuzzy system is modular — plugs in after VLM works, does not block other experiments
- Paper writing starts Week 3, not Week 7 — avoids last-minute rush

## 8. Dependencies

```
torch>=2.0
open-clip-torch
torchvision
scikit-learn
scikit-fuzzy
matplotlib
seaborn
pyyaml
pillow
numpy
scipy
```
