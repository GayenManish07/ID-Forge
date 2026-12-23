# ID-Forge: Cross-Domain Identity Document Forgery Detection

[![Competition](https://img.shields.io/badge/Kaggle-FREUID%20Challenge%202026-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)
[![Conference](https://img.shields.io/badge/IJCAI--ECAI-2026-1f425f)](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)
[![Framework](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/timm-ViT%20%7C%20ConvNeXt-blueviolet)](https://huggingface.co/docs/timm)

**ID-Forge** is a computer vision and digital forensics pipeline developed by **Manish Gayen** for **[The FREUID Challenge 2026 (IJCAI-ECAI 2026)](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)**, hosted on Microblink Fraud Lab's FREUID dataset.

The challenge targets next-generation identity document fraud detection across **physical tampering**, **generative AI (GenAI) digital edits**, and **print-and-capture attacks**, with the central research hurdle being **cross-domain generalization to unseen country document templates**.

---

## Key Highlights

- **Template-Invariant Cross-Domain Architecture (`ViTDeepSets`)**: Combines a frozen `vit_base_patch16_224` patch extractor with a permutation-invariant **Deep Sets** aggregator (`z = rho(sum(phi(x_i)))`) and an adversarial **Gradient Reversal Layer (GRL)** that strips country-template identity from document embeddings.
- **Zero-Template-Leakage Split**: Trains strictly on three source countries (`guinea`, `benin`, `mozambique` — 40,123 samples) and validates generalization on two completely unseen target countries (`egypt`, `mauritius` — 29,229 samples).
- **Comprehensive Forensic & Multi-Paradigm EDA (`notebooks/eda.ipynb`)**: Covers Spatial Rich Model (SRM) high-pass noise residuals, 2D FFT spectral distribution analysis (20,000 balanced samples), Laplacian micro-gradients, CLAHE-amplified `YCrCb` chrominance forensics, ViT `[CLS]` vs. patch probing, a dual-stream **AIDE** (`ConvNeXt-Base` + FFT-ranked `SRM + ResNet-50`) 5-fold ensemble (**0.9689 mean 5-fold CV ROC-AUC**), and **Isotonic Regression** probability calibration.

---

## Documentation Index

For deep technical recall across every component of the repository, see the documentation suite under [`docs/`](docs/):

| Document | Focus |
| :--- | :--- |
| [`docs/architecture.md`](docs/architecture.md) | End-to-end `ViTDeepSets` + Adversarial GRL tensor-shape trace, parameter breakdown, dual-stream AIDE & forensic pipelines, Mermaid diagrams, and repository map |
| [`docs/methodology.md`](docs/methodology.md) | Deep Sets permutation-invariant formulation, Ganin GRL schedule $\alpha(p)$, minimax adversarial loss, cross-domain split rationale, SRM/FFT/AIDE forensic theory, and Isotonic calibration |
| [`docs/data-pipeline.md`](docs/data-pipeline.md) | Verified FREUID dataset statistics (`train.csv` & `sample_submission.csv`), `CrossDomainIDDataset` & `DeepSetsTestDataset` pipelines, left-join zero-padding (`%.6f`), and `.npy` cache catalog |
| [`docs/code-walkthrough.md`](docs/code-walkthrough.md) | Complete walkthrough of `src/train_deepsets.py` & `src/infer_deepsets.py`, CLI flags & `ID_FORGE_DATA_DIR`, cell-by-cell map of all 24 cells in `notebooks/eda.ipynb`, and implementation quirks |
| [`docs/experiments-and-results.md`](docs/experiments-and-results.md) | FREUID Challenge 2026 overview, biometric PAD metrics (APCER @ 1% BPCER / AuDET), Private LB standing (#86 / 269), walkthrough of all 4 figures, hyperparameters, and CLI recipes |

---

## Competition & Leaderboard

- **Competition**: [The FREUID Challenge 2026 - IJCAI-ECAI](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)
- **Organizers**: Microblink Fraud Lab, UniZG FER, and Politecnico di Torino *(May 15 – July 16, 2026; 269 teams / 304 participants, 4,200+ submissions)*
- **Evaluation Metric**: Biometric Presentation Attack Detection (PAD) metrics — **APCER @ 1% BPCER** / **AuDET** *(lower error is better)*
- **Participant / Team**: **Manish Gayen**

| Metric | Value |
| :--- | :--- |
| **Final (Private) Rank** | **#86 / 269 teams** (`▲ 167` spots from Public LB) |
| **Private LB Score (PAD Error)** | **`1.00000`** *(lower is better)* |
| **Total Submissions (Entries)** | **`4`** |
| **Tracked Kaggle Submission** | [`submission.csv`](submission.csv) (`~5.86 MB`, `142,818` rows x `2` cols `id,label`, `0` nulls, `min=0.000000`, `max=1.000000`, `mean=0.496885`, `median=0.495732`, `7` exact zeros [`0.0049%`], `142,811` non-zero [`99.9951%`]) |

![Kaggle Private Leaderboard Standing — Manish Gayen (#86 / 269 teams)](assets/leaderboard.png)

---

## Dataset Overview

The local FREUID training release (`train.csv`) contains **69,352** labeled identity document images across **5 country/document templates** (`40,005` bona-fide `[57.68%]` and `29,347` fraudulent `[42.32%]`; `69,332` digital and `20` non-digital captures):

| Document Template (`type`) | Bona-fide (`0`) | Fraudulent (`1`) | Total | Non-Digital (`is_digital=False`) | Cross-Domain Split Role |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `GUINEA/DL` | 8,001 | 5,388 | 13,389 | 1 | Source (Train) |
| `BENIN/DL` | 8,001 | 5,368 | 13,369 | 1 | Source (Train) |
| `MOZAMBIQUE/DL` | 8,001 | 5,364 | 13,365 | 1 | Source (Train) |
| `EGYPT/DL` | 8,000 | 7,867 | 15,867 | 2 | Unseen Target (Validation) |
| `MAURITIUS/ID` | 8,002 | 5,360 | 13,362 | 15 | Unseen Target (Validation) |
| **Total** | **40,005** | **29,347** | **69,352** | **20** | **40,123 Train / 29,229 Val** |

- **Public Test Images ([`test/README.md`](test/README.md))**: `7,821` JPEG images (training images documented in [`train/README.md`](train/README.md); raw datasets available on the [Kaggle FREUID Data Page](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data)).
- **Submission Template (`sample_submission.csv`) & Tracked Entry ([`submission.csv`](submission.csv))**: `142,818` total test IDs (`id,label`). The submitted Kaggle entry is committed at [`submission.csv`](submission.csv) (~5.86 MB, fixed-point `%.6f`, `7,821` public-test predictions + `134,997` placeholder rows; see [`docs/data-pipeline.md`](docs/data-pipeline.md) for full statistics). During local standalone inference, `src/infer_deepsets.py` aligns predictions for all discovered local test images against `sample_submission.csv`, zero-pads remaining private-test IDs to `0.000000`, and exports fixed-point decimals (`%.6f`) without scientific notation.

---

## Architecture: ViT + Deep Sets + Adversarial GRL

Exploratory t-SNE projections of pretrained ViT features revealed that raw document embeddings cluster predominantly by **country/document template** rather than **authenticity**. To force the detector to rely on template-agnostic forgery cues instead of memorizing country layouts, `src/train_deepsets.py` implements **`ViTDeepSets`**:

```mermaid
flowchart LR
    IMG["Input Document Image (224x224 RGB)"] --> VIT["Frozen ViT Backbone (vit_base_patch16_224)"]
    VIT --> DROP["Drop CLS Token -> 196 Spatial Patches (B, 196, 768)"]
    DROP --> PHI["Deep Sets phi MLP (768 -> 512 -> GELU -> LayerNorm -> 512)"]
    PHI --> POOL["Permutation-Invariant Pooling (sum / mean / max)"]
    POOL --> RHO["Deep Sets rho MLP (512 -> 512 -> GELU -> LayerNorm -> 256)"]
    RHO --> EMB["Template-Invariant Document Embedding (B, 256)"]
    EMB --> FHEAD["Forgery Head (Linear 256 -> 1)"]
    FHEAD --> FLOSS["BCEWithLogitsLoss (Authenticity)"]
    EMB --> GRL["Gradient Reversal Layer (GRL, dynamic alpha 0 -> 1)"]
    GRL --> THEAD["Template Head (Linear 256 -> 3 Source Countries)"]
    THEAD --> TLOSS["CrossEntropyLoss (lambda_template = 1.0)"]
```

### Formulation & Training Mechanics

1. **Permutation-Invariant Patch Set Aggregation**: Dropping the global `[CLS]` token and pooling transformed patch embeddings removes fixed spatial template structure:
   $$z = \rho\left(\sum_{i=1}^{196} \phi(x_i)\right)$$
   (`sum`, `mean`, and `max` pooling are supported via `--pool-type`; default is `sum`).
2. **Adversarial Domain Invariance**: A Gradient Reversal Layer (GRL) multiplies gradients flowing back from `template_head` by $-\alpha$, encouraging `doc_embed` to be indistinguishable across source country templates while remaining maximally discriminative for forgery detection:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\hat{y}_{\text{forgery}}, y_{\text{forgery}}) + \lambda_{\text{template}} \cdot \mathcal{L}_{\text{CE}}(\hat{y}_{\text{template}}, y_{\text{template}})$$
   where $\alpha$ follows the standard smooth ramp schedule $\alpha(p) = \frac{2}{1 + e^{-10p}} - 1$ over training progress $p = \text{epoch} / \text{epochs}$.

### Default Hyperparameters (`src/train_deepsets.py`)

| Parameter | Default Value | Notes |
| :--- | :--- | :--- |
| Backbone | `vit_base_patch16_224` (`timm`) | Frozen by default (`--unfreeze-backbone` optional) |
| Input Resolution | `224 x 224` (Bicubic) | ImageNet mean/std normalization |
| Deep Sets `phi` / `rho` | `768 -> 512 -> 512` / `512 -> 512 -> 256` | `GELU` + `LayerNorm`, `sum` pooling |
| Optimizer | `AdamW` | `lr=1e-4`, `weight_decay=1e-4` |
| LR Scheduler | `ReduceLROnPlateau` | `mode='max'` on target ROC-AUC, `factor=0.5`, `patience=2` |
| Adversarial Weight | `lambda_template = 1.0` | Dynamic GRL `alpha` ramping `0 -> 1` |
| Training Schedule | Up to `30` epochs, batch size `32` | AMP mixed precision, early stopping `patience=5` |

---

## Forensic EDA & Experimental Benchmarks

All exploratory analyses and comparative modeling experiments are preserved cleanly (with heavy cell outputs stripped) in [`notebooks/eda.ipynb`](notebooks/eda.ipynb):

| Stage / Experiment | Feature Representation & Method | Validation Setup | Key Metric / Finding |
| :--- | :--- | :--- | :--- |
| **SRM + 2D FFT Spectral Analysis** | 3-kernel 3x3 SRM filter bank + 2D FFT log-magnitude PMR, variance & 1D radial profile | 10,000 real vs. 10,000 fake (512x512) | Visualizes subtle spectral peak shifts while exposing strong overlap across global radial profiles |
| **OOD CV Design** | `GroupKFold(5)` & `StratifiedGroupKFold(5)` grouped by `type` + Albumentations physical capture pipeline | Template-disjoint splits | Simulates private-leaderboard unseen document layouts |
| **ViT Patch Probing (KNN)** | Frozen `vit_base_patch16_224` 196 patches flattened -> PCA-50 -> KNN (`K=15`) | 5-fold CV (10,000 stratified sample) | **0.8830** ROC-AUC |
| **ViT Patch Probing (LogReg)** | Frozen `vit_base_patch16_224` 196 patches flattened -> PCA-50 -> Logistic Regression | 5-fold CV (10,000 stratified sample) | **0.8989** ROC-AUC |
| **Bagged ViT `[CLS]` KNN** | Full `69,352 x 768` `[CLS]` cache + 10-bagged distance-weighted KNN (`N=2000`, `K=9`) | Full training feature cache | Fast non-parametric baseline for local test inference |
| **AIDE Hybrid Dual-Stream + Isotonic Calibration** | Frozen `convnext_base` (224x224, 1024-d) + FFT-ranked Top-2 High/Low 32x32 patches -> 5x5 SRM -> `ResNet-50` (2048-d) -> 5-fold MLP (`3072 -> 512 -> 128 -> 1`, GELU, Dropout 0.3) + OOF `IsotonicRegression` | 5-fold Stratified CV (all 69,352 samples) | **0.9689** mean Val ROC-AUC (Folds: `0.9693`, `0.9697`, `0.9691`, `0.9673`, `0.9691`) |
| **ViT + Deep Sets + Adversarial GRL** | Frozen `vit_base_patch16_224` patch set -> Deep Sets (`phi`, `sum`, `rho`) + GRL domain discriminator (`src/train_deepsets.py`) | Strict cross-domain (`Guinea/Benin/Mozambique` -> `Egypt/Mauritius`) | Standalone cross-domain pipeline + UMAP embedding analysis |

> Note: `notebooks/eda.ipynb` also includes side-by-side visual forensics (Laplacian edge-discontinuity maps, median-blur noise residuals, CLAHE-amplified noise variance, and CLAHE-amplified `YCrCb` `Cr` chrominance maps) as well as a differentiable end-to-end AIDE fine-tuning prototype (`Cell 23`).

---

## Forensic Visualizations

### 1. SRM Noise Residual & 2D FFT Magnitude Analysis (`EGYPT/DL`)

Comparing an authentic document against a generative forgery in RGB, Spatial Rich Model (SRM) residual space, and 2D FFT log-magnitude space:

![Forensic Spectral Analysis: EGYPT/DL](assets/freuid_srm_fft.png)

### 2. Large-Scale FFT Magnitude Distribution (10,000 Samples / Class)

Peak-to-Mean Ratio (PMR), spectral variance density, and 1D radial power spectrum averaged across 20,000 balanced samples:

![FFT Magnitude Distribution Analysis](assets/fft_distribution_analysis.png)

### 3. Target-Domain UMAP Embeddings (`ViTDeepSets`)

256-dimensional `ViTDeepSets` embeddings extracted on the unseen target validation countries (`egypt` and `mauritius`), showing authenticity separation on the left *(note: the right panel displays dummy domain label `0` assigned to target-domain samples during validation because GRL template labels are only defined over source domains)*:

![Target Domain UMAP Embeddings](assets/target_domain_embeddings.png)

---

## Repository Structure

```text
ID-Forge/
├── assets/
│   ├── fft_distribution_analysis.png   # 20k-sample SRM + FFT distribution plots
│   ├── freuid_srm_fft.png              # Authentic vs. forged EGYPT/DL SRM & FFT grid
│   ├── leaderboard.png                 # Kaggle Private Leaderboard standing (#86 / 269 teams)
│   └── target_domain_embeddings.png    # Unseen target-domain UMAP projection
├── docs/
│   ├── architecture.md                 # End-to-end ViTDeepSets, GRL, AIDE & forensic architectures
│   ├── code-walkthrough.md             # Scripts, CLI flags, 24-cell notebook map & quirks
│   ├── data-pipeline.md                # FREUID stats, Dataset classes, zero-padding & .npy caches
│   ├── experiments-and-results.md      # PAD metrics, LB standing, figure walkthroughs & CLI recipes
│   └── methodology.md                  # Deep Sets, GRL math, cross-domain split & forensic theory
├── notebooks/
│   └── eda.ipynb                       # 24-cell EDA, forensic, AIDE & calibration notebook (outputs stripped)
├── src/
│   ├── train_deepsets.py               # ViT + Deep Sets + Adversarial GRL training & UMAP script
│   └── infer_deepsets.py               # Standalone test-set inference & Kaggle submission generator
├── test/
│   └── README.md                       # Kaggle download & placement instructions for 7,821 test JPEGs
├── train/
│   └── README.md                       # Kaggle download & placement instructions for 69,352 train JPEGs
├── .gitignore                          # Tracks submission.csv & data READMEs; ignores images, .pth, .npy & other CSVs
├── LICENSE                             # MIT License (code & documentation)
├── requirements.txt                    # Python dependencies across training, inference & EDA
├── submission.csv                      # Tracked Kaggle submission entry (~5.86 MB, 142,818 rows, %.6f)
└── README.md
```

---

## Setup & Data Placement

### 1. Install Dependencies

```bash
git clone https://github.com/GayenManish07/ID-Forge.git
cd ID-Forge
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download the Kaggle Competition Dataset

Download the FREUID dataset directly from the **[Kaggle Competition Data Page](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data)** ([Competition Overview](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)). Ensure your [Kaggle API credentials](https://www.kaggle.com/docs/api) are configured and competition rules are accepted, then download and extract the archive into the repository root (or any custom directory referenced via `--data-dir` or `ID_FORGE_DATA_DIR`):

```bash
kaggle competitions download -c the-freuid-challenge-2026-ijcai-ecai
unzip the-freuid-challenge-2026-ijcai-ecai.zip -d .
```

Expected local layout (all raw images, `.pth` checkpoints, `.npy` caches, and auxiliary CSVs remain ignored by `.gitignore`; see [`train/README.md`](train/README.md) and [`test/README.md`](test/README.md) for folder-level details):

```text
ID-Forge/
├── train/                  # 69,352 training JPEG images (train/*.jpeg) + tracked train/README.md
├── test/                   # 7,821 public test JPEG images (test/*.jpeg) + tracked test/README.md
├── train.csv               # Columns: id, image_path, label, is_digital, type
├── sample_submission.csv   # 142,818 test IDs (id, label)
├── submission.csv          # Tracked Kaggle submission entry (~5.86 MB, 142,818 rows)
└── checkpoints/            # Saved .pth model weights (not committed; auto-created by src/train_deepsets.py)
```

> **Reproducibility & Dataloader Notes**:
> - **No `.pth` checkpoints are committed** to Git (`checkpoints/` and `*.pth` are gitignored). Reproduce `checkpoints/best_model_vit_deepsets_domain_adaptation.pth` locally by running `python src/train_deepsets.py`.
> - `src/infer_deepsets.py` filters `test/` strictly by image extensions `('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')`, so keeping `test/README.md` in `test/` is completely safe and ignored by the dataloader.

---

## Usage

### Train `ViTDeepSets` (Cross-Domain Source -> Unseen Target)

```bash
# Default run (uses current directory or $ID_FORGE_DATA_DIR)
python src/train_deepsets.py

# Custom dataset path and hyperparameters
python src/train_deepsets.py \
  --data-dir /path/to/freuid \
  --train-domains guinea benin mozambique \
  --test-domains egypt mauritius \
  --pool-type sum \
  --batch-size 32 \
  --epochs 30 \
  --lr 1e-4 \
  --lambda-template 1.0 \
  --checkpoint-dir checkpoints \
  --plot-path assets/target_domain_embeddings.png
```

Run `python src/train_deepsets.py --help` to inspect all supported flags.

### Run Inference & Generate Kaggle Submission

```bash
# Default run (loads checkpoints/best_model_vit_deepsets_domain_adaptation.pth)
python src/infer_deepsets.py

# Explicit paths
python src/infer_deepsets.py \
  --data-dir /path/to/freuid \
  --weights-path checkpoints/best_model_vit_deepsets_domain_adaptation.pth \
  --sample-sub-path sample_submission.csv \
  --output deep_sets_submission.csv
```

Run `python src/infer_deepsets.py --help` to view all CLI options.

---

## Author

**Manish Gayen** — [GitHub (@GayenManish07)](https://github.com/GayenManish07)

---

## License

This repository's code and documentation are released under the **MIT License** — see [`LICENSE`](LICENSE) for details. Copying, modification, and reuse are permitted with attribution. The FREUID dataset remains subject to the FREUID Challenge 2026 / Microblink Fraud Lab Kaggle competition terms.
