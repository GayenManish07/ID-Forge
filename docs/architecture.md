# Architecture Guide

This document details the complete system architecture of **ID-Forge**, covering both the production cross-domain **ViT + Deep Sets + Adversarial GRL** detector (`src/train_deepsets.py`, `src/infer_deepsets.py`) and the comparative forensic and dual-stream **AIDE** pipelines developed in [`notebooks/eda.ipynb`](../notebooks/eda.ipynb).

---

## 1. Design Goal: Breaking Template Memorization

Exploratory t-SNE projections of pretrained Vision Transformer (`vit_base_patch16_224`) representations on the FREUID dataset ([`notebooks/eda.ipynb`](../notebooks/eda.ipynb), Cells 5–6) revealed a central failure mode of naive document forgery classifiers: **raw pretrained embeddings cluster primarily by country/document template (`type`) rather than authenticity (`label`)**. Because private evaluation introduces unseen national document layouts, any model that encodes fixed spatial template landmarks risks collapsing out-of-domain.

ID-Forge addresses this through two complementary architectural families:

1. **Production Pipeline (`ViTDeepSets` + GRL)**: Extracts patch-level visual tokens with a frozen `vit_base_patch16_224` backbone, discards the global `[CLS]` token, aggregates the 196 patch embeddings with a permutation-invariant **Deep Sets** network ($\phi \rightarrow \text{Pool} \rightarrow \rho$), and attaches a **Gradient Reversal Layer (GRL)** domain discriminator to strip residual country-template signals from the 256-dimensional document embedding.
2. **Exploratory Forensic & Hybrid Pipelines (`notebooks/eda.ipynb`)**: Evaluates handcrafted frequency/noise forensics (SRM high-pass filter banks, 2D FFT spectra, Laplacian micro-gradients, CLAHE-amplified noise and `YCrCb` chrominance), classical linear/non-parametric probes on ViT features, and a dual-stream **AIDE** (`ConvNeXt-Base` semantic branch + FFT-ranked `SRM + ResNet-50` patchwise noise branch) 5-fold ensemble with Isotonic Regression calibration.

---

## 2. Production Pipeline: `ViTDeepSets` + Adversarial GRL

Implemented in [`src/train_deepsets.py`](../src/train_deepsets.py) and replicated standalone for inference in [`src/infer_deepsets.py`](../src/infer_deepsets.py).

### End-to-End Architecture Diagram

```mermaid
flowchart TD
    IN["Input RGB Image - Shape: (B, 3, 224, 224)"] --> VIT["Frozen ViT-Base Backbone (vit_base_patch16_224, num_classes=0)"]
    VIT --> TOK["All ViT Tokens - Shape: (B, 197, 768)"]
    TOK --> DROP["Drop CLS Token at index 0 - Shape: (B, 196, 768)"]
    DROP --> PHI["Deep Sets phi MLP: Linear(768->512) -> GELU -> LayerNorm(512) -> Linear(512->512)"]
    PHI --> PHIOUT["Transformed Patch Set - Shape: (B, 196, 512)"]
    PHIOUT --> POOL["Permutation-Invariant Pooling over dim=1 (sum / mean / max) - Shape: (B, 512)"]
    POOL --> RHO["Deep Sets rho MLP: Linear(512->512) -> GELU -> LayerNorm(512) -> Linear(512->256)"]
    RHO --> EMB["Template-Invariant Document Embedding (doc_embed) - Shape: (B, 256)"]

    EMB --> FHEAD["Forgery Head: Linear(256->1) - Shape: (B, 1)"]
    FHEAD --> FLOSS["BCEWithLogitsLoss (Training) / Sigmoid Probability (Inference)"]

    EMB --> GRL["Gradient Reversal Layer (GRL): Forward Identity, Backward -alpha * grad"]
    GRL --> THEAD["Template Head: Linear(256->3 Source Countries) - Shape: (B, 3)"]
    THEAD --> TLOSS["CrossEntropyLoss weighted by lambda_template = 1.0"]
```

### Exact Tensor Shape Trace

The table below tracks every intermediate activation for batch size $B$ under the default configuration (`image_size=224`, `backbone="vit_base_patch16_224"`, `hidden_dim=512`, `embed_dim=256`, `pool_type="sum"`, `num_templates=3`):

| Stage | Module / Operation | Output Tensor Shape | Dtype / Notes |
| :--- | :--- | :--- | :--- |
| **Input** | `CrossDomainIDDataset` / `DeepSetsTestDataset` | `[B, 3, 224, 224]` | RGB, Bicubic resize, ImageNet mean/std normalized |
| **Backbone** | `self.backbone.forward_features(x)` | `[B, 197, 768]` | 1 `[CLS]` token + $14 \times 14 = 196$ spatial patch tokens |
| **Token Slicing** | `features[:, 1:, :]` | `[B, 196, 768]` | Drops `[CLS]` at index `0` to remove global layout token |
| **Local Network ($\phi$)** | `Linear(768, 512) -> GELU -> LayerNorm(512) -> Linear(512, 512)` | `[B, 196, 512]` | Applied independently and identically to each of the 196 patches |
| **Set Pooling** | `phi_out.sum(dim=1)` (or `.mean(dim=1)` / `.max(dim=1)[0]`) | `[B, 512]` | Collapses the unordered patch set into a fixed vector |
| **Global Network ($\rho$)** | `Linear(512, 512) -> GELU -> LayerNorm(512) -> Linear(512, 256)` | `[B, 256]` | Produces `doc_embed` (also extracted for UMAP visualization) |
| **Forgery Head** | `self.forgery_head(doc_embed)` (`Linear(256, 1)`) | `[B, 1]` | Flattened via `.view(-1)` to `[B]` for `BCEWithLogitsLoss`; `sigmoid` at inference |
| **Gradient Reversal** | `GradientReversal.apply(doc_embed, alpha)` | `[B, 256]` | Identity in forward pass (`x.view_as(x)`); negates & scales grad by $-\alpha$ in backward pass |
| **Template Head** | `self.template_head(reversed_embed)` (`Linear(256, 3)`) | `[B, 3]` | Predicts source country (`guinea=0`, `benin=1`, `mozambique=2`) for `CrossEntropyLoss` |

### Parameter Budget Breakdown

Under the default `freeze_backbone=True` setting, only the Deep Sets networks and linear classification heads are updated during training, while the full `state_dict` (`166` tensors: `150` `backbone.*` + `16` head/MLP tensors; `86,852,100` total parameters) is persisted in `checkpoints/best_model_vit_deepsets_domain_adaptation.pth` (`347,481,338` bytes / ~331.4 MB):

| Component | Sub-Layers | Parameters | Trainable by Default? |
| :--- | :--- | ---: | :--- |
| **`backbone`** (`vit_base_patch16_224`, `num_classes=0`) | Patch embed + 12 ViT blocks + final LayerNorm (`150` `backbone.*` state-dict entries) | 85,798,656 | No (toggle via `--unfreeze-backbone`) |
| **`phi`** (Patch MLP) | `Linear(768->512)` (393,728) + `LayerNorm(512)` (1,024) + `Linear(512->512)` (262,656) | **657,408** | Yes |
| **`rho`** (Document MLP) | `Linear(512->512)` (262,656) + `LayerNorm(512)` (1,024) + `Linear(512->256)` (131,328) | **395,008** | Yes |
| **`forgery_head`** | `Linear(256->1)` | **257** | Yes |
| **`template_head`** (`num_templates=3`) | `Linear(256->3)` | **771** | Yes |
| **Total Trainable (Default)** | `phi` + `rho` + `forgery_head` + `template_head` | **1,053,444** | **Yes (~1.2% of full model)** |

---

## 3. Exploratory & Comparative Pipelines (`notebooks/eda.ipynb`)

Before converging on `ViTDeepSets`, the project systematically explored three complementary paradigms in [`notebooks/eda.ipynb`](../notebooks/eda.ipynb):

### 3.1 Dual-Stream AIDE Architecture (Cells 17–23)

Inspired by the AIDE framework, the notebook builds a dual-branch hybrid detector combining a **Semantic Feature Extractor (SFE)** with a frequency-guided **Patchwise Feature Extractor (PFE)**, followed by a 5-fold MLP ensemble and Isotonic Regression calibration:

```mermaid
flowchart LR
    RAW["Input Document Image (RGB)"] --> R224["Resize 224x224 + ImageNet Norm"]
    RAW --> R512["Resize 512x512 + ImageNet Norm"]

    R224 --> CONV["ConvNeXt-Base (timm, num_classes=0) - SFE Branch"]
    CONV --> FSEM["f_semantic - Shape: (B, 1024)"]

    R512 --> UNFOLD["Unfold into 256 Patches of 32x32 - Shape: (B, 256, 3, 32, 32)"]
    UNFOLD --> FFTSCORE["2D FFT Outer-Ring Score (dist > 8 pixels)"]
    FFTSCORE --> TOPK["Select Top-2 Highest and Top-2 Lowest Freq Patches"]
    TOPK --> UPSCALE["Bilinear Interpolate to 256x256 - Shape: (B*2, 3, 256, 256) each"]
    UPSCALE --> SRM5["Fixed 5x5 Depthwise SRMFilter (groups=3)"]
    SRM5 --> RES50["Headless ResNet-50 (IMAGENET1K_V2) - PFE Branch"]
    RES50 --> AVG["Mean over 2 patches each, then (f_low + f_high)/2 - Shape: (B, 2048)"]

    FSEM --> CAT["Concatenate f_patch and f_semantic - Shape: (B, 3072)"]
    AVG --> CAT
    CAT --> MLP["AIDEDiscriminator MLP: 3072 -> 512 (GELU, Drop 0.3) -> 128 (GELU) -> 1"]
    MLP --> ISO["5-Fold Ensemble Sigmoid Mean -> IsotonicRegression Calibration"]
```

Two training modes exist for AIDE in the notebook:

- **Feature-Cached Mode (Cells 17–22)**: Freezes `ConvNeXt-Base` and `ResNet-50`, pre-extracts the `69,352 x 3,072` feature matrix to `aide_train_features.npy` (~812.7 MB), trains 5-fold `AIDEDiscriminator` MLPs (`StratifiedKFold`, 15 epochs, `AdamW`), and fits an out-of-fold `IsotonicRegression` calibrator.
- **End-to-End Fine-Tuning Prototype (Cell 23)**: `AIDEEndToEnd` keeps the 2D FFT patch-ranking step inside `torch.no_grad()` to save VRAM while allowing gradients to backpropagate through both `ConvNeXt-Base`, `ResNet-50` (after fixed `SRMFilter`), and the MLP head using gradient accumulation (`BATCH_SIZE=8`, `ACCUMULATION_STEPS=4`, AMP mixed precision, 4 folds).

### 3.2 Forensic Spectral & Spatial Analysis Pipelines (Cells 1, 14–16)

| Pipeline | Notebook Cell(s) | Core Signal Operators | Output / Forensic Target |
| :--- | :--- | :--- | :--- |
| **3×3 SRM + 2D FFT Distribution** | Cell 1 | 3-kernel 3×3 `SRMFilterBank` (`Conv2d(3, 3, k=3)`) on 512×512 RGB → channel mean → shifted 2D FFT log-magnitude `20 * log(\|F\| + 1e-8)` | PMR KDE, Spectral Variance KDE, 1D Radial Power Spectrum across 20,000 balanced samples (`assets/fft_distribution_analysis.png`) |
| **RGB + Raw FFT + Median Noise Grid** | Cell 14 | Grayscale 2D FFT (`20 * log(\|F\| + 1)`) + `absdiff(gray, medianBlur(gray, 5))` | Visual side-by-side comparison on `EGYPT/DL` |
| **Laplacian Micro-Gradient vs. Noise** | Cell 15 | Inverted `cv2.Laplacian(gray, CV_64F)` magnitude + `medianBlur(5)` residual | Splicing / sharp edge-transition discontinuities vs. sensor noise |
| **CLAHE Noise & `YCrCb` `Cr` Forensics** | Cell 16 | `medianBlur(7)` noise + CLAHE (`clipLimit=5.0`, `INFERNO`) and `YCrCb` `Cr` channel + CLAHE (`clipLimit=4.0`, `JET`) | Generative AI texture-variance mismatch & subtle color bleeding |

### 3.3 ViT Embedding Geometry & Classical Probes (Cells 5–11)

- **Flattened Patch Token Probe (Cells 5–9)**: Extracts `features[:, 1:, :]` (`[B, 196, 768]`), flattens to `150,528` dimensions, compresses via `PCA(n_components=50)`, and evaluates 2D t-SNE clustering, per-template 2D PCA SVMs (`linear`, `rbf`, `poly`), 5-fold Logistic Regression (`0.8989` ROC-AUC), and 5-fold KNN (`K=15`, `0.8830` ROC-AUC) on a 10,000-image stratified subset.
- **Full-Dataset `[CLS]` Bagged KNN (Cells 10–11)**: Caches all `69,352 x 768` ViT `[CLS]` tokens to `train_features.npy` (~203.2 MB) and averages predictions over 10 stratified subsampled distance-weighted KNNs (`SAMPLE_SIZE=2000`, `K=9`).

---

## 4. Repository Map

```text
ID-Forge/
├── assets/                                   # Tracked static figures & leaderboard evidence
│   ├── fft_distribution_analysis.png         # 20k-sample SRM+FFT PMR, variance & 1D radial spectrum
│   ├── freuid_srm_fft.png                    # EGYPT/DL Authentic vs. Generative Forgery SRM & FFT grid
│   ├── leaderboard.png                       # Kaggle Private LB standing (#86 / 269 teams)
│   └── target_domain_embeddings.png          # ViTDeepSets 256-d UMAP projection on unseen targets
├── docs/                                     # Comprehensive documentation suite
│   ├── architecture.md                       # System architectures, tensor shapes & repo map (this file)
│   ├── methodology.md                        # Deep Sets, GRL math, domain split & forensic theory
│   ├── data-pipeline.md                      # Dataset stats, parsing, submission padding & .npy caches
│   ├── code-walkthrough.md                   # Script walkthroughs, CLI flags, 24-cell notebook map & quirks
│   └── experiments-and-results.md            # FREUID metrics, LB result, figure walkthroughs & CLI recipes
├── notebooks/
│   └── eda.ipynb                             # 24-cell forensic EDA, probing, AIDE & calibration notebook
├── src/
│   ├── train_deepsets.py                     # ViTDeepSets + GRL cross-domain training & UMAP script
│   └── infer_deepsets.py                     # Standalone test inference & Kaggle submission formatter
├── test/
│   └── README.md                             # Kaggle download & placement instructions for 7,821 test JPEGs
├── train/
│   └── README.md                             # Kaggle download & placement instructions for 69,352 train JPEGs
├── .gitignore                                # Tracks submission.csv & data READMEs; ignores images, .pth, .npy & other CSVs
├── requirements.txt                          # Core, visualization & forensic Python dependencies
├── submission.csv                            # Tracked Kaggle submission entry (~5.86 MB, 142,818 rows, %.6f)
└── README.md                                 # Project overview, quickstart & documentation index
```

### Ignored Local Runtime Artifacts (Not Tracked in Git)

| Local Path / File | Role | Producer |
| :--- | :--- | :--- |
| `train/*.jpeg`, `test/*.jpeg`, `train.csv`, `sample_submission.csv` | FREUID competition images & metadata ([Kaggle Data Page](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data); see [`train/README.md`](../train/README.md) & [`test/README.md`](../test/README.md)) | `kaggle competitions download -c the-freuid-challenge-2026-ijcai-ecai` |
| `checkpoints/best_model_vit_deepsets_domain_adaptation.pth` | Best target-AUC `ViTDeepSets` weights (~331.4 MB; **no `.pth` checkpoints committed** in Git) | Reproducible via `src/train_deepsets.py` |
| `train_features.npy`, `train_labels.npy` | Cached ViT `[CLS]` `(69352, 768)` embeddings | `notebooks/eda.ipynb` (Cell 10) |
| `aide_train_features.npy`, `aide_train_labels.npy` | Cached AIDE `(69352, 3072)` dual-stream embeddings | `notebooks/eda.ipynb` (Cell 17) |
| `deep_sets_submission.csv`, `final_submission.csv`, `calibrated_submission.csv`, `submission_fixed.csv` | Auxiliary 142,818-row CSVs (ignored; only the submitted Kaggle entry [`submission.csv`](../submission.csv) is tracked) | `src/infer_deepsets.py`, `notebooks/eda.ipynb` |

---

## Related Documentation

- **Mathematical & Forensic Foundations**: [`docs/methodology.md`](methodology.md)
- **Dataset Breakdown & Caching**: [`docs/data-pipeline.md`](data-pipeline.md)
- **Code & 24-Cell Notebook Map**: [`docs/code-walkthrough.md`](code-walkthrough.md)
- **Competition Results & Visual Walkthrough**: [`docs/experiments-and-results.md`](experiments-and-results.md)
