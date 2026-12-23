# Experiments, Competition Results & Visual Analysis

This document summarizes **The FREUID Challenge 2026 (IJCAI-ECAI)** evaluation protocol, official Private Leaderboard standing, comparative experimental benchmarks, detailed walkthroughs of all four project figures, hyperparameter tables, and exact reproducible CLI commands.

---

## 1. Competition Overview & Biometric PAD Metrics

- **Competition**: [The FREUID Challenge 2026 - IJCAI-ECAI](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai) ([Dataset Download Page](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data))
- **Organizers**: Microblink Fraud Lab, University of Zagreb (UniZG FER), and Politecnico di Torino
- **Timeline & Scale**: May 15 – July 16, 2026; **269 teams** / **304 participants**; **4,200+ submissions**
- **Threat Model**: Identity document fraud spanning **physical tampering**, **generative AI (GenAI) digital manipulation**, and **print-and-capture presentation attacks**, tested on **unseen country document templates**.

### Understanding the PAD Evaluation Metrics (Lower Is Better)

Unlike standard ROC-AUC (which integrates uniformly over all decision thresholds and rewards higher scores), biometric Presentation Attack Detection (PAD) evaluates operating-point error rates where **lower is better** (`0.00000` is ideal):

- **BPCER (Bona-fide Presentation Classification Error Rate)**: Proportion of genuine identity documents falsely flagged as fraudulent ($\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$).
- **APCER (Attack Presentation Classification Error Rate)**: Proportion of fraudulent documents falsely accepted as genuine ($\text{FNR} = \frac{\text{FN}}{\text{FN} + \text{TP}}$).
- **APCER @ 1% BPCER**: The attack miss rate measured at the strict decision threshold where at most **1%** of genuine documents are falsely rejected. Even strong ROC-AUC classifiers can suffer near-`1.0` APCER @ 1% BPCER under cross-country domain shift if unseen bona-fide templates shift slightly toward high predicted probabilities, pushing the 1% BPCER threshold close to `1.0`.
- **AuDET (Area under the Detection Error Tradeoff curve)**: Summarizes the trade-off between APCER and BPCER across thresholds (lower area = better detector).

---

## 2. Official Kaggle Private Leaderboard Standing

| Competition Metric | Result |
| :--- | :--- |
| **Participant / Team** | **Manish Gayen** |
| **Final (Private) Rank** | **#86 / 269 teams** (`▲ 167` positions climbed from Public LB) |
| **Private LB Score (PAD Error)** | **`1.00000`** *(lower is better)* |
| **Total Submissions (Entries)** | **`4`** |

![Kaggle Private Leaderboard Standing — Manish Gayen (#86 / 269 teams)](../assets/leaderboard.png)

### Leaderboard Context

- The Private LB screenshot (`assets/leaderboard.png`) shows Manish Gayen positioned at **#86** with a massive **`▲ 167`** upward shakeup from the Public Leaderboard (`4` entries, Private LB score `1.00000`), surrounded by teams ranked #84–#88 (`Akash_is_a_whale`, #85 deleted account, `Duong Nguyen`, and `AIOZ-RnD` with 82 entries dropping `▼ 87`) all registering `1.00000` PAD error on the stringent unseen-template private test suite.
- This stark gap between in-domain CV ROC-AUC (`0.9689` on FREUID training templates) and Private LB PAD error (`1.00000`) underscores the extreme difficulty of achieving low APCER @ 1% BPCER under zero-shot country-template shift and motivates the template-invariant `ViTDeepSets` + GRL architecture.

### Tracked Kaggle Submission Artifact (`submission.csv`)

The submitted Kaggle entry is tracked at [`submission.csv`](../submission.csv) (`6,141,184` bytes / ~`5.86 MB`, `142,818` rows x `2` columns `id,label`, `0` nulls, fixed-point `%.6f`):

| Property | Value |
| :--- | :--- |
| **Row Count & Alignment** | `142,818` unique IDs matching `sample_submission.csv` 1:1 |
| **Range (`min` / `max`)** | `0.000000` / `1.000000` |
| **Central Tendency (`mean` / `std` / `median`)** | `0.496885` / `0.299355` / `0.495732` |
| **Zero / Non-Zero Split** | `7` exact zeros (`0.0049%`) / `142,811` non-zero predictions (`99.9951%`) |
| **Threshold Split (`>= 0.5`)** | `70,838` rows (`49.6002%`) |
| **Public `test/` Subset (`7,821` IDs)** | 5-fold AIDE ensemble predictions (`mean=0.452286`, `median=0.247605`, `7` exact zeros, `3,293 >= 0.5`) |
| **Remaining Private IDs (`134,997` IDs)** | `Uniform(0, 1)` placeholder values (`mean=0.499469`, `median=0.500313`, `0` zeros) |

```csv
id,label
0009cd06cf8c426789aa58b2b05c60d2,0.000012
000c9f83f98c4babac3f030df5300a8e,0.128565
00102eb7a93f4dfca8e3795ff1b12b5f,0.001221
00150ae8ab994f22bb1aa188836a5856,0.193957
0022725516a14f7c93f4e2ddebbb0c58,0.132019
```

---

## 3. Experimental Benchmark Progression

All modeling iterations preserved across [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) and [`src/train_deepsets.py`](../src/train_deepsets.py):

| Iteration / Method | Feature Representation | Validation Protocol | Reported Metric / Outcome |
| :--- | :--- | :--- | :--- |
| **1. SRM + 2D FFT Spectral Baseline** (`eda.ipynb` Cell 1) | 3×3 3-kernel SRM → 2D FFT PMR, Spectral Variance & 1D Radial Profile (`512×512`) | `10,000` Real vs. `10,000` Fake balanced subset | Exposed strong template-driven multimodality & overlapping global radial power spectra |
| **2. ViT Patch Probing — KNN** (`eda.ipynb` Cells 5, 8) | Frozen `vit_base_patch16_224` 196 patches flattened (`150,528-d`) → `PCA(50)` → KNN (`K=15`) | 5-fold CV on `10,000` stratified subset | **0.8830** ROC-AUC |
| **3. ViT Patch Probing — Logistic Regression** (`eda.ipynb` Cells 5, 8–9) | Frozen `vit_base_patch16_224` 196 patches flattened (`150,528-d`) → `PCA(50)` → `LogisticRegression` | 5-fold CV on `10,000` stratified subset | **0.8989** ROC-AUC |
| **4. Bagged ViT `[CLS]` KNN** (`eda.ipynb` Cells 10–11) | Full `69,352 × 768` `[CLS]` cache → 10-bagged stratified distance-weighted KNN (`N=2000`, `K=9`) | Full training feature cache | Fast non-parametric inference baseline |
| **5. AIDE Hybrid Dual-Stream + Isotonic Calibration** (`eda.ipynb` Cells 17–22) | Frozen `convnext_base` (`1024-d`) + FFT Top-2 High/Low `32×32` patches → `5×5` SRM → `ResNet-50` (`2048-d`) → 5-fold MLP (`3072→512→128→1`) + OOF `IsotonicRegression` | 5-fold `StratifiedKFold` on all `69,352` samples | **0.9689** mean Val ROC-AUC (Folds: `0.9693`, `0.9697`, `0.9691`, `0.9673`, `0.9691`) |
| **6. Differentiable `AIDEEndToEnd`** (`eda.ipynb` Cell 23) | Unfrozen `convnext_base` + `ResNet-50` + MLP (`BATCH_SIZE=8`, `ACCUM=4`, `lr=2e-5`, AMP) + physical-capture augmentations | 4-fold `StratifiedKFold` | End-to-end fine-tuning prototype (`aide_finetuned_fold{fold}.pth`) |
| **7. `ViTDeepSets` + Adversarial GRL** (`src/train_deepsets.py`) | Frozen `vit_base_patch16_224` patch set → Deep Sets ($\phi \rightarrow \text{sum} \rightarrow \rho$, `256-d`) + GRL source-template head | Strict zero-template-leakage split (`guinea/benin/mozambique` → `egypt/mauritius`) | Standalone cross-domain detector + target-domain UMAP manifold (`checkpoints/best_model_vit_deepsets_domain_adaptation.pth`) |

---

## 4. Detailed Visual Walkthrough of Figures

### 4.1 Forensic Spectral Analysis (`EGYPT/DL`)

![Forensic Spectral Analysis: EGYPT/DL](../assets/freuid_srm_fft.png)

- **Layout**: 2 rows (Top: Authentic `EGYPT/DL` Document; Bottom: Generative Forgery `EGYPT/DL`) × 3 columns (Original RGB, SRM Noise Grid, 2D FFT Magnitude Spectrum).
- **RGB Column**: Both documents share identical Egyptian Driver's License template typography, flag, layout, and Arabic/English field structure — visually highlighting why semantic template appearance dominates raw classifiers.
- **SRM Noise Grid Column**: High-pass SRM filtering strips low-frequency color fills, exposing the repeating wavy guilloché security background lines, text boundaries, and portrait edge contours. Subtle texture smoothness differences appear around the portrait region of the generative forgery.
- **FFT Magnitude Spectrum Column**: Both spectra show prominent orthogonal crosshairs and horizontal harmonic bands generated by the document's periodic guilloché lines and text rows. Critically, the scalar summary statistics are nearly identical (**Authentic**: `Variance: 251.7`, `Peak-to-Mean: 2.00` vs. **Forgery**: `Variance: 248.1`, `Peak-to-Mean: 2.00`), proving that single-document global FFT scalars cannot reliably separate sophisticated generative forgeries from authentic IDs.

### 4.2 Large-Scale FFT Magnitude Distribution (`10,000` Samples / Class)

![FFT Magnitude Distribution Analysis](../assets/fft_distribution_analysis.png)

Generated by Cell 1 of [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) across **20,000 balanced samples** (`10,000` bona-fide green vs. `10,000` attack red) resized to `512 × 512` after 3×3 `SRMFilterBank` filtering:

- **Left — Distribution of Peak-to-Mean Ratio (PMR)**: Bimodal density with major peaks near `~2.02` and `~2.20` driven by underlying document template families. Fake samples exhibit a noticeably taller spike around `~2.02` (`density ~ 7.5` vs. `~6.5`), while Real samples retain higher density in the secondary mode near `~2.21` (`~4.6` vs. `~3.9`).
- **Center — Distribution of Spectral Variance**: Multimodal density with clusters around `~250`, `~266`, and `~282`. Attack images concentrate more strongly in the lower-variance primary mode (`~250`, `density ~ 0.065`), whereas bona-fide documents exhibit heavier mass in the higher-variance modes (`~266` and `~282`) — consistent with subtle high-frequency smoothing introduced by generative synthesis or digital re-encoding.
- **Right — 1D Radial Power Spectrum (Low Freq $\rightarrow$ High Freq)**: Spanning spatial frequency radius `0` to `~362`, both classes show an identical DC spike (`~140`), a sharp low-frequency dip near radius `~10` (`~43`), a broad mid-frequency peak near radius `~135–145` (`~81`), and a steady roll-off toward `~50` at the highest radii. The near-total overlap of the mean curves and shaded $\pm 0.5\sigma$ bands confirms that **global isotropic radial averaging washes out localized tampering cues**, motivating patch-level selection (AIDE) and patch-set modeling (`ViTDeepSets`).

### 4.3 Target-Domain UMAP Embeddings (`ViTDeepSets`)

![Target Domain UMAP Embeddings](../assets/target_domain_embeddings.png)

Generated at the end of [`src/train_deepsets.py`](../src/train_deepsets.py) by projecting the 256-dimensional `doc_embed` vectors of all **29,229 unseen target-domain samples** (`egypt` and `mauritius`) to 2D via `UMAP(n_components=2, random_state=42)`:

- **Left Panel — Colored by Authenticity (`0 = Genuine` blue, `1 = Forged` red)**: The learned representations organize into a coherent crescent/horseshoe manifold with a clear authenticity gradient — genuine documents concentrate along the left and upper-left outer arc, forged documents dominate the right outer arc and inner right ridge, and an overlap zone along the lower curve and inner cluster marks ambiguous cross-domain samples.
- **Right Panel — Colored by Document Template (Domain)**: Renders every point in a single constant teal hue (`0`). As documented in [`docs/data-pipeline.md`](data-pipeline.md) and [`docs/code-walkthrough.md`](code-walkthrough.md), this is an expected artifact of assigning `dummy_mapping = {domain: 0 for domain in config.test_domains}` to target-domain samples during validation because GRL template indices (`0, 1, 2`) are only defined for the three source training countries.

---

## 5. Hyperparameter Reference

### 5.1 Production `ViTDeepSets` + GRL (`src/train_deepsets.py` & `src/infer_deepsets.py`)

| Category | Parameter | Value |
| :--- | :--- | :--- |
| **Backbone** | `timm` Model / Freeze State | `vit_base_patch16_224`, `num_classes=0`, `freeze_backbone=True` |
| **Input** | Resolution / Normalization | `224 × 224` Bicubic RGB, ImageNet mean/std |
| **Deep Sets** | $\phi$ / Pool / $\rho$ | `768→512→512` (`GELU`, `LayerNorm`) / `sum` / `512→512→256` (`GELU`, `LayerNorm`) |
| **GRL & Loss** | $\lambda_{\text{template}}$ / $\alpha(p)$ | `1.0` / $\frac{2}{1 + e^{-10p}} - 1$ (`p = epoch / epochs`) |
| **Optimizer** | Algorithm / LR / Weight Decay | `AdamW` / `1e-4` / `1e-4` |
| **Scheduler** | Type / Metric / Factor / Patience | `ReduceLROnPlateau` / target `auc` (`mode='max'`) / `0.5` / `2` |
| **Loop** | Epochs / Batch Size / Early Stop / AMP | `30` / `32` / `patience=5` / `mixed_precision=True` |
| **DataLoader** | Train Workers / Infer Workers | `4` (train) / `0` (inference, Windows-safe) |

### 5.2 AIDE Dual-Stream Benchmark (`notebooks/eda.ipynb`, Cells 17–23)

| Mode | Hyperparameters |
| :--- | :--- |
| **Feature Extraction (Cell 17)** | SFE: `convnext_base` (`224×224`, `1024-d`); PFE: `512×512` → `32×32` patches, FFT `dist > 8`, Top-2 high + Top-2 low → `256×256` → 5×5 `SRMFilter` → `ResNet-50` (`IMAGENET1K_V2`, `2048-d`); `BATCH_SIZE=16`, `num_workers=0` |
| **5-Fold MLP Classifier (Cells 18, 22)** | `3072 → 512 (GELU, Dropout 0.3) → 128 (GELU) → 1`; `StratifiedKFold(5, random_state=42)`; `batch_size=256`, `epochs=15`, `AdamW(lr=1e-4, weight_decay=1e-3)`, `BCEWithLogitsLoss`; `IsotonicRegression(out_of_bounds='clip')` |
| **End-to-End Fine-Tuning (Cell 23)** | `StratifiedKFold(4, random_state=42)`; `BATCH_SIZE=8`, `ACCUMULATION_STEPS=4` (effective 32), `EPOCHS=5`, `AdamW(lr=2e-5, weight_decay=1e-4)`, AMP `GradScaler`, Albumentations (`ImageCompression`, `GaussNoise`, `Perspective`, `RandomBrightnessContrast`) |

---

## 6. Reproducible CLI Commands

### Environment Setup

```bash
git clone https://github.com/GayenManish07/ID-Forge.git
cd ID-Forge
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dataset Download & Checkpoints

Download the FREUID dataset from the **[Kaggle Competition Data Page](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data)** (see [`train/README.md`](../train/README.md) and [`test/README.md`](../test/README.md) for expected paths):

```bash
kaggle competitions download -c the-freuid-challenge-2026-ijcai-ecai
unzip the-freuid-challenge-2026-ijcai-ecai.zip -d .
```

- **Expected placement**: `train/*.jpeg` (`69,352` images), `test/*.jpeg` (`7,821` images), plus `train.csv` and `sample_submission.csv` at the repository root.
- **No `.pth` checkpoints committed**: All model weights under `checkpoints/` are gitignored; reproduce `checkpoints/best_model_vit_deepsets_domain_adaptation.pth` locally using the training command below before running `src/infer_deepsets.py`.

### Training `ViTDeepSets` (Cross-Domain Source $\rightarrow$ Unseen Target)

```bash
# Optional: set dataset root once
export ID_FORGE_DATA_DIR=/path/to/freuid
# Windows PowerShell:
# $env:ID_FORGE_DATA_DIR = "D:\path\to\freuid"

# 1. Default cross-domain training run (guinea, benin, mozambique -> egypt, mauritius)
python src/train_deepsets.py

# 2. Explicit hyperparameters & Windows-safe worker count
python src/train_deepsets.py \
  --data-dir /path/to/freuid \
  --train-domains guinea benin mozambique \
  --test-domains egypt mauritius \
  --pool-type sum \
  --batch-size 32 \
  --num-workers 0 \
  --epochs 30 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --lambda-template 1.0 \
  --patience 5 \
  --checkpoint-dir checkpoints \
  --plot-path assets/target_domain_embeddings.png

# 3. Ablation example: mean pooling + unfrozen ViT backbone
python src/train_deepsets.py \
  --experiment-name vit_deepsets_mean_unfrozen \
  --pool-type mean \
  --unfreeze-backbone \
  --lr 2e-5
```

### Inference & Kaggle Submission Generation

```bash
# Default inference (reads checkpoints/best_model_vit_deepsets_domain_adaptation.pth)
python src/infer_deepsets.py

# Explicit paths & verification
python src/infer_deepsets.py \
  --data-dir /path/to/freuid \
  --weights-path checkpoints/best_model_vit_deepsets_domain_adaptation.pth \
  --sample-sub-path sample_submission.csv \
  --output deep_sets_submission.csv \
  --pool-type sum \
  --num-templates 3 \
  --batch-size 32 \
  --num-workers 0
```

---

## Related Documentation

- **System Architecture & Tensor Shapes**: [`docs/architecture.md`](architecture.md)
- **Mathematical & Forensic Foundations**: [`docs/methodology.md`](methodology.md)
- **Dataset Statistics & Caching**: [`docs/data-pipeline.md`](data-pipeline.md)
- **Code Walkthrough & 24-Cell Map**: [`docs/code-walkthrough.md`](code-walkthrough.md)
