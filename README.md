# nnfl-proj

## Overview

Masters-level research project (49275 Neural Networks and Fuzzy Logic) exploring Vision-Language Models for ultrasound image diagnosis. Few-shot classification and anomaly localization using clinical text prompts. Targeting IEEE publication quality.

## Project Structure
```
project/
├── CLAUDE.md
├── project.md          # Assignment specification
├── plan.md             # Strategic plan and timeline
├── src/                # Source code
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model definitions (CLIP, BiomedCLIP, baselines)
│   ├── training/       # Training and fine-tuning loops
│   ├── evaluation/     # Metrics, visualization, ablation studies
│   └── utils/          # Shared utilities
├── notebooks/          # Exploration and experiment notebooks
├── configs/            # Experiment configurations
├── results/            # Experiment outputs, figures, tables
└── paper/              # IEEE-format research article
```

## Data

- **Location**: `~/var/data/` (NOT in the project directory)
- **BUSI dataset**: `~/var/data/busi/Dataset_BUSI_with_GT/` — breast ultrasound, 3 classes (normal, benign, malignant) with segmentation masks
- **TN3K dataset**: `~/var/data/tn3k/` — thyroid nodule segmentation, 2,879 train + 614 test images with masks
- **Thyroid Cancer**: `~/var/data/thyroid-cancer/Thyroid Data/` — 3,115 images, 2 classes (0=benign, 1=malignant)
- NEVER commit data files to the repository

## Tech Stack

- **Hardware**: Mac Mini M4 (Apple Silicon), Google Colab as fallback
- **ML Framework**: MLX (Apple Silicon GPU acceleration) as primary, PyTorch as fallback
- **Models**: BiomedCLIP, CLIP, PubMedCLIP — compare all three
- **Python**: Use modern Python (3.11+), type hints where helpful

## Key Technical Decisions
- MLX-first approach for local development; ensure code can fall back to PyTorch/CUDA for Colab
- Few-shot learning focus: 5/10/20 samples per class — run multiple random samplings for confidence intervals
- Must include a fuzzy logic component (course requirement) — e.g., fuzzy confidence thresholding, neuro-fuzzy fusion
- Cross-dataset validation (BUSI → thyroid) for generalization evidence

## Code Conventions
- Keep code modular and reproducible
- Use configuration files for experiment parameters, not hardcoded values
- Log all experiment results with hyperparameters for reproducibility
- Seed random number generators for reproducible few-shot sampling
- Write clear docstrings for public functions

## Publication Standards
- All figures must be publication-quality (high DPI, clear labels, no default matplotlib styling)
- Statistical rigor: confidence intervals on few-shot results, significance tests where appropriate
- Follow IEEE format for the paper
- Target venue: IEEE ISBI or similar medical imaging conference
