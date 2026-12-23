# Code Walkthrough & Notebook Map

This document serves as a complete engineering recall guide for **ID-Forge**, walking through [`src/train_deepsets.py`](../src/train_deepsets.py), [`src/infer_deepsets.py`](../src/infer_deepsets.py), all CLI flags and environment variables, a cell-by-cell map of all **24 cells** in [`notebooks/eda.ipynb`](../notebooks/eda.ipynb), and honest implementation notes/quirks observed directly in the source code.

---

## 1. Environment Variable & CLI Fast-Help Pattern

Both production scripts (`src/train_deepsets.py` and `src/infer_deepsets.py`) share two clean CLI ergonomics:

1. **`ID_FORGE_DATA_DIR` Environment Variable**: `_default_data_dir()` resolves `os.environ.get("ID_FORGE_DATA_DIR", ".")`. Setting this variable avoids repeating `--data-dir` across training and inference commands.
2. **Instant `--help` Short-Circuit**: Both scripts define `Config`/`InferConfig` and `parse_args()` at the top of the file using `from __future__ import annotations`, and immediately check:
   ```python
   if __name__ == "__main__" and any(flag in sys.argv[1:] for flag in ("-h", "--help")):
       parse_args()
   ```
   This prints CLI help instantaneously **before** importing heavy libraries (`torch`, `timm`, `matplotlib`, `umap`).

---

## 2. Walkthrough: `src/train_deepsets.py` (552 Lines)

Organized into six numbered sections:

### Section 1 — Configuration & CLI (`Config`, `parse_args`, lines 17–154)

`Config` is a `@dataclass` encapsulating all paths, domain lists, model dimensions, and training hyperparameters, plus two computed properties:
- `device`: returns `cuda` if available, else `cpu`.
- `num_templates`: returns `len(self.train_domains)` (default `3`).

| CLI Flag | Config Field | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--data-dir` | `data_dir` | `str` | `$ID_FORGE_DATA_DIR` or `"."` | Root folder containing `train.csv` and image folders |
| `--csv-file` | `csv_file` | `str` | `"train.csv"` | Metadata CSV filename relative to `--data-dir` |
| `--checkpoint-dir` | `checkpoint_dir` | `str` | `"checkpoints"` | Directory for saving `best_model_<experiment_name>.pth` |
| `--plot-path` | `plot_path` | `str` | `"assets/target_domain_embeddings.png"` | Destination path for 2D UMAP/t-SNE figure |
| `--experiment-name` | `experiment_name` | `str` | `"vit_deepsets_domain_adaptation"` | Suffix for best model checkpoint filename |
| `--train-domains` | `train_domains` | `str+` | `["guinea", "benin", "mozambique"]` | Source country domains for training |
| `--test-domains` | `test_domains` | `str+` | `["egypt", "mauritius"]` | Unseen target country domains for validation |
| `--backbone` | `backbone` | `str` | `"vit_base_patch16_224"` | Pretrained `timm` Vision Transformer identifier |
| `--pool-type` | `pool_type` | `choice` | `"sum"` | Deep Sets pooling (`sum`, `mean`, `max`) |
| `--image-size` | `image_size` | `int` | `224` | Square Bicubic resize target |
| `--hidden-dim` | `hidden_dim` | `int` | `512` | Hidden dimension of $\phi$ and $\rho$ MLPs |
| `--embed-dim` | `embed_dim` | `int` | `256` | Output dimension of `doc_embed` |
| `--batch-size` | `batch_size` | `int` | `32` | Mini-batch size for train & val DataLoaders |
| `--num-workers` | `num_workers` | `int` | `4` | `DataLoader` worker count |
| `--epochs` | `epochs` | `int` | `30` | Maximum training epochs |
| `--lr` | `learning_rate` | `float` | `1e-4` | `AdamW` initial learning rate |
| `--weight-decay` | `weight_decay` | `float` | `1e-4` | `AdamW` weight decay |
| `--patience` | `patience` | `int` | `5` | Early stopping patience on target ROC-AUC |
| `--lambda-template` | `lambda_template` | `float` | `1.0` | Weight on adversarial template Cross-Entropy loss |
| `--unfreeze-backbone` | `freeze_backbone` | `flag` | `False` (`freeze=True`) | Unfreezes ViT backbone weights for fine-tuning |
| `--no-amp` | `mixed_precision` | `flag` | `False` (`amp=True`) | Disables PyTorch Automatic Mixed Precision |

### Section 2 — Dataset (`CrossDomainIDDataset`, lines 186–234)

- Loads `train.csv`, drops rows with missing `label`, parses `domain = str(x).split('/')[0].lower()`, and keeps rows matching the requested `domains`.
- Returns `(image, label, template_id)` where `image` is `[3, 224, 224]`, `label` is `float`, and `template_id` is `int`.

### Section 3 — Model Architecture (`GradientReversal`, `ViTDeepSets`, lines 240–325)

- `GradientReversal`: custom `torch.autograd.Function` returning `x.view_as(x)` forward and `(grad_output.neg() * ctx.alpha, None)` backward.
- `ViTDeepSets.forward(x, alpha=1.0)`:
  1. `features = self.backbone.forward_features(x)` (`[B, 197, 768]`)
  2. `patches = features[:, 1:, :]` (`[B, 196, 768]`)
  3. `phi_out = self.phi(patches)` (`[B, 196, 512]`)
  4. Pools over `dim=1` using `sum`, `mean`, or `max` (`[B, 512]`)
  5. `doc_embed = self.rho(pooled)` (`[B, 256]`)
  6. Computes `forgery_logits = self.forgery_head(doc_embed)` (`[B, 1]`) and `template_logits = self.template_head(GradientReversal.apply(doc_embed, alpha))` (`[B, num_templates]`).
  7. Returns `(forgery_logits, template_logits, doc_embed)`.

### Section 4 — Loss & Evaluation (`AdversarialDeepSetsLoss`, `compute_metrics`, `evaluate_model`, lines 331–391)

- `AdversarialDeepSetsLoss`: flattens `forgery_logits.view(-1)`, computes `BCEWithLogitsLoss` + `lambda_template * CrossEntropyLoss`, and returns `(total_loss, loss_forgery, loss_template)`.
- `compute_metrics`: thresholds probabilities at `0.5` for accuracy, binary precision, recall, and F1 (`zero_division=0`), and computes `roc_auc_score` with a `0.5` fallback if only one class is present.
- `evaluate_model`: runs `@torch.no_grad()` inference over `val_loader`, handles single-item batches (`if probs.ndim == 0: probs = np.expand_dims(probs, 0)`), and aggregates `auc`, `accuracy`, `precision`, `recall`, `f1`, `loss`, `forgery_loss`, and `template_loss`.

### Section 5 — Visualization (`plot_embeddings`, lines 397–431)

- Projects extracted 256-d `doc_embed` vectors to 2D using `umap.UMAP(n_components=2, random_state=42)` if `umap-learn` is installed (`HAS_UMAP`), automatically falling back to `TSNE(n_components=2, random_state=42, perplexity=30)`.
- Saves a 2-panel `16 x 7` figure (`dpi=300`) colored by Authenticity (`coolwarm`, left) and Document Template (`viridis`, right).

### Section 6 — Training Pipeline (`train_pipeline`, lines 437–547)

- Builds `train_loader` (shuffled source domains) and `val_loader` (unshuffled target domains with `dummy_mapping = {domain: 0}`).
- Configures `AdamW`, `ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)` tracking target `auc`, and `torch.amp.GradScaler('cuda')` when AMP + CUDA are active.
- Each epoch computes `p = float(epoch) / config.epochs` and `alpha = 2. / (1. + np.exp(-10 * p)) - 1`, trains under `torch.amp.autocast(config.device.type, enabled=config.mixed_precision)`, evaluates on unseen target domains, checkpoints `model.state_dict()` whenever `val_metrics['auc'] > best_auc`, and early-stops after `config.patience` non-improving epochs.
- After training finishes, reloads the best checkpoint with `torch.load(checkpoint_path, weights_only=True)`, extracts all `29,229` validation embeddings, and invokes `plot_embeddings(..., method='umap')`.

---

## 3. Walkthrough: `src/infer_deepsets.py` (321 Lines)

Designed as a **self-contained** standalone inference script with four sections:

### Section 1 — Configuration & CLI (`InferConfig`, `parse_args`, lines 17–110)

| CLI Flag | Config Field | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--data-dir` | `data_dir` | `str` | `$ID_FORGE_DATA_DIR` or `"."` | Root folder containing `test/` and `sample_submission.csv` |
| `--test-dir` | `test_dir` | `str \| None` | `None` (`<data-dir>/test`) | Explicit override path to test images directory |
| `--weights-path` | `weights_path` | `str` | `"checkpoints/best_model_vit_deepsets_domain_adaptation.pth"` | Path to trained `.pth` checkpoint |
| `--sample-sub-path` | `sample_sub_path` | `str` | `"sample_submission.csv"` | Template CSV (relative to `--data-dir` or absolute) |
| `--output` | `output_path` | `str` | `"deep_sets_submission.csv"` | Output submission CSV path |
| `--backbone` | `backbone` | `str` | `"vit_base_patch16_224"` | Must match training backbone |
| `--pool-type` | `pool_type` | `choice` | `"sum"` | Must match training pool mode (`sum`, `mean`, `max`) |
| `--num-templates` | `num_templates` | `int` | `3` | Must match number of source domains in checkpoint |
| `--image-size` | `image_size` | `int` | `224` | Must match training input size |
| `--hidden-dim` | `hidden_dim` | `int` | `512` | Must match training `phi`/`rho` hidden size |
| `--embed-dim` | `embed_dim` | `int` | `256` | Must match training `doc_embed` size |
| `--batch-size` | `batch_size` | `int` | `32` | Inference mini-batch size |
| `--num-workers` | `num_workers` | `int` | `0` | Worker count (`0` recommended on Windows) |

### Sections 2–4 — Standalone Model, `DeepSetsTestDataset` & `run_inference` (lines 130–321)

- Instantiates `ViTDeepSets` with `pretrained=False` inside `timm.create_model(...)` so offline inference loads weights purely from `--weights-path` without attempting a network download.
- Loads weights with `torch.load(cfg.weights_path, map_location=cfg.device, weights_only=True)` and switches to `model.eval()`.
- Runs `@torch.no_grad()` + `torch.amp.autocast(cfg.device.type)`, converts `forgery_logits` to probabilities via `torch.sigmoid(f_logits).squeeze(-1)`, and guards single-sample trailing batches with `if probs.ndim == 0: probs = probs.unsqueeze(0)`.
- Left-joins `pred_df` onto `sample_submission.csv` (falling back to `test.csv`), casts `label` to `float64`, zero-pads all missing IDs to `0.0`, and writes `to_csv(cfg.output_path, index=False, float_format='%.6f')`.

---

## 4. Complete 24-Cell Map of `notebooks/eda.ipynb`

All 24 cells in [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) are Python code cells (kernel `compete`, Python `3.12.13`, heavy outputs stripped for repository hygiene). Both 1-indexed (`Cell 1–24`) and 0-indexed (`[0]–[23]`) references are listed below:

### Phase A: Spectral Statistics, Dataset EDA & OOD Split Design (Cells 1–4)

| Cell (1-idx / 0-idx) | Lines | Title / Purpose | Key Components & Outputs |
| :---: | ---: | :--- | :--- |
| **Cell 1** (`[0]`) | 162 | **20k-Sample SRM + 2D FFT Distribution Analysis** | `SRMFilterBank` (3x3 kernels `q1`, `q2`, `q3`), `get_radial_profile()`, `process_image()` at 512×512 over 10,000 real + 10,000 fake samples (`random_state=42`); plots PMR KDE, Variance KDE, and 1D Radial Power Spectrum → saves `fft_distribution_analysis.png`. |
| **Cell 2** (`[1]`) | 58 | **Initial Class & Side-by-Side Visual EDA** | Early exploratory template plotting label balance, document-type counts, and `visualize_fraud_vs_real()` helper (uses earlier schema placeholders `train_labels.csv`, `document_type`, `image_id`). |
| **Cell 3** (`[2]`) | 79 | **OOD `GroupKFold(5)` + Print-and-Capture Augmentations** | Groups by `type` for template-disjoint 5-fold CV; defines Albumentations `384x384` pipeline (`Perspective`, `RandomBrightnessContrast`, `MotionBlur`, `ISONoise`, `ImageCompression` 50–90) + `FREUIDDataset`. |
| **Cell 4** (`[3]`) | 47 | **Digital Status EDA & `StratifiedGroupKFold(5)`** | Plots `label` vs. `is_digital` and top-15 `type` distributions; creates composite stratum `label + "_" + is_digital` and splits via `StratifiedGroupKFold(5)` grouped by `type`. |

### Phase B: ViT Representation Geometry & Classical Probing (Cells 5–12)

| Cell (1-idx / 0-idx) | Lines | Title / Purpose | Key Components & Outputs |
| :---: | ---: | :--- | :--- |
| **Cell 5** (`[4]`) | 138 | **ViT `[CLS]` vs. Flattened Patch t-SNE (10k Sample)** | Stratified 10,000-image sample through frozen `vit_base_patch16_224`; compares `[CLS]` (`768-d`) vs. flattened patches (`150,528-d`) → `PCA(50)` → 2D t-SNE colored by Bona-fide vs. Fraudulent. |
| **Cell 6** (`[5]`) | 54 | **2×2 t-SNE Diagnostic: Authenticity vs. Document Type** | Plots Row 1 (Real vs. Fake) above Row 2 (`type` colored with `tab20`) for both `[CLS]` and patch embeddings — visually proving template dominance. |
| **Cell 7** (`[6]`) | 70 | **Per-Template 2D PCA + SVM Decision Boundaries** | Fits `SVC` with `linear`, `rbf`, and `poly` kernels (`class_weight='balanced'`) on local 2D PCA projections of `patch_features` for the top 3 document types (3×3 contour grid). |
| **Cell 8** (`[7]`) | 33 | **5-Fold Linear & KNN Probing on Patch PCA-50** | `cross_val_predict(..., cv=5, method='predict_proba')` on `patch_features_pca`: `LogisticRegression(max_iter=1000)` (**0.8989** AUC) and `KNeighborsClassifier(n_neighbors=15)` (**0.8830** AUC). |
| **Cell 9** (`[8]`) | 127 | **ViT Patch PCA-50 + LogReg Test Inference** | Refits PCA-50 + Logistic Regression on all 10k sampled patch features and runs test inference over `test.csv`/`sample_submission.csv` → `submission.csv`. |
| **Cell 10** (`[9]`) | 74 | **Full-Dataset ViT `[CLS]` Feature Extraction** | Runs all `69,352` training images (`batch_size=64`, `num_workers=0`) through `vit_base_patch16_224` `[CLS]` token → saves `train_features.npy` `(69352, 768)` and `train_labels.npy`. |
| **Cell 11** (`[10]`) | 104 | **10-Bagged Stratified Distance-Weighted KNN** | Fits `10` `KNeighborsClassifier(n_neighbors=9, weights='distance')` models on stratified `2,000`-sample subsets of `train_features.npy`; runs ViT test inference on `public_test/public_test` → `submission.csv`. |
| **Cell 12** (`[11]`) | 56 | **Early Template Alignment & Uniform Random Fill** | Left-joins `submission.csv` onto `sample_submission.csv` and fills missing rows with `np.random.uniform(0.0, 1.0)` (later superseded by zero-padding in Cell 21). |

### Phase C: Spatial & Chrominance Digital Forensics (Cells 13–16)

| Cell (1-idx / 0-idx) | Lines | Title / Purpose | Key Components & Outputs |
| :---: | ---: | :--- | :--- |
| **Cell 13** (`[12]`) | 73 | **RGB Visual Inspection Grid (Top 3 Templates)** | 3×4 grid plotting 2 Real (`#2ca02c` border) + 2 Fake (`#d62728` border) images per document type (`random_state=42`). |
| **Cell 14** (`[13]`) | 79 | **2×3 Forensic Grid: RGB, 2D FFT & Noise Residual** | Compares 1 Real vs. 1 Fake of the top template (`EGYPT/DL`, `random_state=42`): RGB, grayscale `20*log(\|F\|+1)` (`inferno`), and `medianBlur(5)` noise residual. |
| **Cell 15** (`[14]`) | 73 | **2×3 Micro-Gradient Grid: Laplacian vs. Noise** | Compares Real vs. Fake (`random_state=56`): RGB, inverted `cv2.Laplacian(gray, CV_64F)` edge-discontinuity map, and `medianBlur(5)` residual. |
| **Cell 16** (`[15]`) | 89 | **2×4 Advanced Morph Forensics Grid** | Adds CLAHE-amplified `medianBlur(7)` noise (`clipLimit=5.0`, `INFERNO`) and CLAHE-amplified `YCrCb` `Cr` chrominance (`clipLimit=4.0`, `JET`) alongside RGB and Laplacian map (`random_state=56`). |

### Phase D: AIDE Dual-Stream Modeling, Calibration & Fine-Tuning (Cells 17–24)

| Cell (1-idx / 0-idx) | Lines | Title / Purpose | Key Components & Outputs |
| :---: | ---: | :--- | :--- |
| **Cell 17** (`[16]`) | 154 | **AIDE Hybrid Feature Extraction (`69352 x 3072`)** | Defines 5×5 `SRMFilter` and `AIDEFeatureExtractor` (`convnext_base` 1024-d + FFT-ranked Top-2 high/low 32×32 patches → 256×256 → SRM → `ResNet-50` 2048-d); saves `aide_train_features.npy` & `aide_train_labels.npy`. |
| **Cell 18** (`[17]`) | 82 | **5-Fold `AIDEDiscriminator` MLP Training** | `StratifiedKFold(5)` on `aide_train_features.npy`: trains `3072 -> 512 -> 128 -> 1` MLP (`GELU`, `Dropout(0.3)`, `batch_size=256`, `15` epochs, `AdamW lr=1e-4, wd=1e-3`) → **0.9689** mean Val ROC-AUC. |
| **Cell 19** (`[18]`) | 131 | **AIDE 5-Fold Test Inference & Padding** | Re-instantiates `AIDEFeatureExtractor`, predicts all `7,821` images in `test/` averaged across the 5 MLPs, merges with `sample_submission.csv`, and saves `submission.csv`. |
| **Cell 20** (`[19]`) | 11 | **Fixed-Point Scientific Notation Cleanup** | Re-saves `submission.csv` with `float_format='%.6f'` to eliminate scientific notation. |
| **Cell 21** (`[20]`) | 41 | **Exact Zero-Padding of Extra/Private Test IDs** | Scans `test/` for true image stems, overwrites the `134,997` non-local rows with exact `0.000000`, and exports `final_submission.csv` (`float_format='%.6f'`). |
| **Cell 22** (`[21]`) | 101 | **OOF `IsotonicRegression` Probability Calibration** | Retrains 5-fold `AIDEDiscriminator` selecting best epoch by minimum val BCE loss to obtain clean OOF probabilities, fits `IsotonicRegression(out_of_bounds='clip')`, calibrates `valid_mask = (label > 0.0)`, and saves `calibrated_submission.csv`. |
| **Cell 23** (`[22]`) | 213 | **Differentiable `AIDEEndToEnd` 4-Fold Fine-Tuning** | Unfreezes both `ConvNeXt-Base` and `ResNet-50` (FFT patch ranking kept in `torch.no_grad()`), adds Albumentations compression/noise/perspective augmentations, uses AMP + gradient accumulation (`BATCH_SIZE=8`, `ACCUMULATION_STEPS=4`, `EPOCHS=5`, `lr=2e-5`), saves `aide_finetuned_fold{fold}.pth`. |
| **Cell 24** (`[23]`) | 0 | **Empty Trailing Code Cell** | Blank cell at end of notebook (`0` lines, `0` outputs). |

---

## 5. Honest Implementation Notes & Engineering Quirks

Documenting these exact code-level behaviors prevents subtle surprises when reproducing or extending the repository:

1. **Standalone Model Copy in `src/infer_deepsets.py`**: `GradientReversal` and `ViTDeepSets` are intentionally duplicated inside `src/infer_deepsets.py` (with `pretrained=False`) so inference runs as a single zero-import-dependency script. Any architectural change to `phi`, `rho`, or heads in `src/train_deepsets.py` must be mirrored in `src/infer_deepsets.py`.
2. **Windows `DataLoader` `num_workers=0` vs. `4`**: `src/infer_deepsets.py` (and heavy feature-extraction cells in `eda.ipynb`) default to `num_workers=0` to avoid Windows `spawn` deadlocks, whereas `src/train_deepsets.py` defaults to `--num-workers 4`. On Windows systems that hang at training startup, pass `--num-workers 0`.
3. **Hardcoded `224` in Corrupt-Image Fallback**: Both `CrossDomainIDDataset.__getitem__` and `DeepSetsTestDataset.__getitem__` catch decode exceptions and return `torch.zeros((3, 224, 224))` rather than `(3, image_size, image_size)`. If running with a non-default `--image-size` (and encountering a corrupt file), tensor stacking would fail unless the fallback matches `image_size`.
4. **Unused `is_train` Flag in `CrossDomainIDDataset`**: `CrossDomainIDDataset` stores `self.is_train = is_train` but applies the exact same deterministic Bicubic resize + ImageNet normalization to both training and validation splits (no random augmentations are applied during `ViTDeepSets` training).
5. **Validation `total_loss` Includes Dummy `template_loss`**: During validation, `evaluate_model()` runs `model(images)` with default `alpha=1.0` and evaluates `CrossEntropyLoss` against the dummy target label `0`. While this inflates the logged `Val Loss` scalar, **checkpoint selection, early stopping, and `ReduceLROnPlateau` exclusively track `val_metrics['auc']`**, which depends solely on `forgery_logits` and is completely unaffected by `template_head`.
6. **Single-Color Target Domain UMAP Panel**: Because `val_dataset` maps both `egypt` and `mauritius` to dummy template ID `0`, the right-hand panel of `assets/target_domain_embeddings.png` renders every point as `0` rather than coloring Egypt and Mauritius separately.
7. **Notebook Hardcoded Paths & Minor Comment Drift**:
   - Cells in `notebooks/eda.ipynb` retain hardcoded `DATA_DIR = r'D:\coding\idcard'` from original local experimentation; early cells (Cells 2, 4, 5, 10) reference `train_labels.csv` and Cell 11 references `public_test/public_test`, before the final dataset schema (`train.csv` / `test/`).
   - Cell 23 (`AIDEEndToEnd`) sets `BATCH_SIZE = 8` and `ACCUMULATION_STEPS = 4` (actual effective batch size = `32`), while its inline comment reads `Simulates a batch size of 16 (4 * 4)`.
   - `notebooks/eda.ipynb` uses OpenCV (`cv2.imread`) + Albumentations default bilinear `Resize`, whereas `src/train_deepsets.py` and `src/infer_deepsets.py` use PIL + `torchvision` `InterpolationMode.BICUBIC`.
   - Cell 18's `AIDEDiscriminator` checkpoints were kept in memory (`best_models`), whereas Cell 22 retrains fresh 5-fold MLPs (optimizing val loss instead of val AUC) to fit the Isotonic calibrator applied to `final_submission.csv`.

---

## Related Documentation

- **System Architecture & Tensor Shapes**: [`docs/architecture.md`](architecture.md)
- **Mathematical & Forensic Theory**: [`docs/methodology.md`](methodology.md)
- **Dataset Statistics & Caches**: [`docs/data-pipeline.md`](data-pipeline.md)
- **Competition Results & Visual Analysis**: [`docs/experiments-and-results.md`](experiments-and-results.md)
