# Data Pipeline & Feature Caching

This document records the exact statistics of the **FREUID Challenge 2026** dataset as verified on disk, details the training and inference `Dataset` pipelines in [`src/train_deepsets.py`](../src/train_deepsets.py) and [`src/infer_deepsets.py`](../src/infer_deepsets.py), explains the submission alignment and zero-padding protocol, and catalogs all local `.npy` feature caches and submission artifacts.

---

## 1. FREUID Dataset Statistics & Download

Raw dataset images and metadata CSVs are hosted on Kaggle and excluded from Git; tracked placeholder instructions live in [`train/README.md`](../train/README.md) and [`test/README.md`](../test/README.md).

- **Competition Data Page**: [https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data)
- **Competition Overview**: [https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)
- **Kaggle CLI Download**:
  ```bash
  kaggle competitions download -c the-freuid-challenge-2026-ijcai-ecai
  unzip the-freuid-challenge-2026-ijcai-ecai.zip -d .
  ```
- **Expected Placement**: `train/*.jpeg` (`69,352` images), `test/*.jpeg` (`7,821` images), plus `train.csv` and `sample_submission.csv` at the repository root. Note that `DeepSetsTestDataset` in [`src/infer_deepsets.py`](../src/infer_deepsets.py) filters files strictly by `('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')`, so `test/README.md` is safely ignored during inference.

### 1.1 Training Metadata (`train.csv`)

Verified directly from `train.csv` (`69,352` rows, `5` columns, `0` null entries, `69,352` unique MD5-formatted 32-character hex IDs):

| Column | Dtype | Description | Example Value |
| :--- | :--- | :--- | :--- |
| `id` | `str` | Unique 32-char hexadecimal document identifier | `0000e24edb864abe8b0defa703742dcb` |
| `image_path` | `str` | Relative path to JPEG file (all `69,352` prefixed with `train/`) | `train/0000e24edb864abe8b0defa703742dcb.jpeg` |
| `label` | `int64` | Binary target: `0` = Bona-fide (genuine), `1` = Fraudulent (attack) | `1` |
| `is_digital` | `bool` | `True` for digital capture/generation, `False` for non-digital/physical capture | `True` |
| `type` | `str` | Country & document template string (`COUNTRY/DOCUMENT_TYPE`) | `EGYPT/DL` |

#### Overall Class & Modality Distribution

| Attribute | Category | Count | Share |
| :--- | :--- | ---: | ---: |
| **Authenticity (`label`)** | `0` — Bona-fide (Real) | 40,005 | 57.68% |
| **Authenticity (`label`)** | `1` — Fraudulent (Attack) | 29,347 | 42.32% |
| **Capture Type (`is_digital`)** | `True` — Digital | 69,332 | 99.97% |
| **Capture Type (`is_digital`)** | `False` — Non-Digital | 20 | 0.03% |
| **Total Labeled Samples** | All | **69,352** | **100.00%** |

#### Breakdown by Country / Document Template (`type`)

Every template maintains an approximate `1.585:1` landscape aspect ratio matching the ISO/IEC 7810 ID-1 card standard ($85.60\,\text{mm} \times 53.98\,\text{mm} \approx 1.5858$):

| Document Template (`type`) | Parsed Domain | Bona-fide (`0`) | Fraudulent (`1`) | Total | Fraud Rate | Non-Digital (`0` / `1`) | Native RGB Size `(W x H)` | Split Role (`train_deepsets.py`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `GUINEA/DL` | `guinea` | 8,001 | 5,388 | 13,389 | 40.24% | 1 (`1` / `0`) | `1584 x 1000` | Source (Train, `template_id=0`) |
| `BENIN/DL` | `benin` | 8,001 | 5,368 | 13,369 | 40.15% | 1 (`1` / `0`) | `1585 x 1000` | Source (Train, `template_id=1`) |
| `MOZAMBIQUE/DL` | `mozambique` | 8,001 | 5,364 | 13,365 | 40.13% | 1 (`1` / `0`) | `1000 x 630` | Source (Train, `template_id=2`) |
| `EGYPT/DL` | `egypt` | 8,000 | 7,867 | 15,867 | 49.58% | 2 (`1` / `1`) | `1387 x 875` | Unseen Target (Val, dummy `id=0`) |
| `MAURITIUS/ID` | `mauritius` | 8,002 | 5,360 | 13,362 | 40.11% | 15 (`2` / `13`) | `1585 x 1000` | Unseen Target (Val, dummy `id=0`) |
| **Source Subtotal** | 3 countries | **24,003** | **16,120** | **40,123** | **40.18%** | **3** (`3` / `0`) | — | **Training Set (57.85%)** |
| **Target Subtotal** | 2 countries | **16,002** | **13,227** | **29,229** | **45.25%** | **17** (`3` / `14`) | — | **Validation Set (42.15%)** |
| **Grand Total** | 5 countries | **40,005** | **29,347** | **69,352** | **42.32%** | **20** (`6` / `14`) | — | **Full Dataset (100.00%)** |

Notable dataset observations:

- Each of the 5 templates has almost exactly `8,000–8,002` bona-fide samples, whereas `EGYPT/DL` has substantially more fraudulent samples (`7,867`, nearly 50/50 balanced) than the other four templates (~`5,360–5,388` each).
- Of the `20` non-digital samples (`is_digital=False`), `15` belong to `MAURITIUS/ID` (`13` fraudulent, `2` bona-fide), making the unseen target validation split simultaneously test new country layouts, a new card type (`ID` vs. `DL`), and physical capture shifts.

### 1.2 Test Set & Submission Schema (`test/` and `sample_submission.csv`)

| Artifact | Count / Schema | Details |
| :--- | :--- | :--- |
| **`sample_submission.csv`** | `142,818` rows x `2` cols (`id`, `label`) | `142,818` unique string IDs; all placeholder `label` values initialized to `0` (`int64`) |
| **`test/` directory** | `7,821` JPEG images | Native sizes observed across sample: `(1585x1000)`, `(1584x1000)`, `(1387x875)`, `(1000x630)` RGB |
| **Overlap (`test/` $\cap$ `sample_submission.csv`)** | `7,821` exact matches (100% of `test/`) | Filename stem (`os.path.splitext(filename)[0]`) matches `sample_submission.csv` `id` directly |
| **Missing / Private Test IDs** | `134,997` rows (`142,818 - 7,821`) | Not present in the local public `test/` release; zero-padded to `0.000000` by `src/infer_deepsets.py` |
| **`train_sample_labels.csv` & `train_sample/`** | `13` rows / `13` JPEGs | Small sample subset shipped in the competition archive (not used by production scripts) |

---

## 2. Production Data Loading & Submission Pipeline

```mermaid
flowchart LR
    subgraph Training ["Training Pipeline (src/train_deepsets.py)"]
        TCSV["train.csv (69,352 rows)"] --> PARSE["Parse lowercase country prefix from type"]
        PARSE --> SRC["Filter Source Domains: guinea, benin, mozambique (40,123)"]
        PARSE --> TGT["Filter Target Domains: egypt, mauritius (29,229)"]
        SRC --> MAP1["Assign template_id: 0, 1, 2"]
        TGT --> MAP2["Assign dummy_mapping: 0 for all targets"]
        MAP1 --> XFM1["PIL RGB -> Bicubic 224x224 -> ImageNet Norm"]
        MAP2 --> XFM2["PIL RGB -> Bicubic 224x224 -> ImageNet Norm"]
    end

    subgraph Inference ["Inference & Submission Pipeline (src/infer_deepsets.py)"]
        TDIR["test/ (7,821 JPEGs)"] --> STEM["Extract filename stem as id"]
        STEM --> XFM3["PIL RGB -> Bicubic 224x224 -> ImageNet Norm"]
        XFM3 --> PRED["ViTDeepSets AMP Inference -> pred_df (7,821 rows)"]
        SSUB["sample_submission.csv (142,818 IDs)"] --> MERGE["Left Join on id (string)"]
        PRED --> MERGE
        MERGE --> PAD["Cast float64 + Fill 134,997 NaNs with 0.0"]
        PAD --> EXPORT["Export CSV with float_format='%.6f'"]
    end
```

### 2.1 `CrossDomainIDDataset` (`src/train_deepsets.py`)

1. **Metadata Loading & Filtering**:
   - Reads `os.path.join(data_dir, csv_file)` and runs `.dropna(subset=['label'])`.
   - Extracts the lowercase country name from `type` (`COUNTRY/DOCUMENT_TYPE`) via `str(x).split('/')[0].lower()`.
   - Filters rows to `df['domain'].isin(self.domains)` and resets the index.
2. **Template ID Assignment (`domain_to_id`)**:
   - For the **source training loader**, `domain_to_id` is omitted, so it defaults to `{domain: idx for idx, domain in enumerate(self.domains)}`, giving `{'guinea': 0, 'benin': 1, 'mozambique': 2}`.
   - For the **target validation loader**, `train_pipeline()` explicitly passes `dummy_mapping = {domain: 0 for domain in config.test_domains}` (`{'egypt': 0, 'mauritius': 0}`), because target samples are never used to update the GRL domain head.
   - **Downstream effect on UMAP plotting**: Because `val_loader` yields `template_id = 0` for every Egyptian and Mauritian document, the right-hand panel of `assets/target_domain_embeddings.png` displays a single uniform color (`0`).
3. **Image Decoding, Transform & Fault Tolerance**:
   - Normalizes the path via `os.path.normpath(os.path.join(self.data_dir, str(row['image_path'])))`.
   - Opens with `PIL.Image.open(img_path).convert('RGB')`.
   - Applies deterministic `torchvision.transforms`:
     - `T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC)` (warps ~`1.585:1` card geometry into a `224 x 224` square).
     - `T.ToTensor()` (scales pixel values from `[0, 255]` to `[0.0, 1.0]`).
     - `T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
   - Wraps decoding in `try / except Exception:` returning `torch.zeros((3, 224, 224))` on unreadable or corrupt images so long training runs never crash.

### 2.2 `DeepSetsTestDataset` & Submission Formatting (`src/infer_deepsets.py`)

1. **Image Discovery & ID Extraction**:
   - Scans `test_dir` (defaults to `<data_dir>/test`) for files ending with `('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')`.
   - Derives `img_id = os.path.splitext(filename)[0]`.
   - Applies the exact same PIL Bicubic `224 x 224` + ImageNet normalization pipeline and zero-tensor corrupt-image fallback.
   - Uses `num_workers=0` by default to prevent Windows `DataLoader` multiprocessing spawn deadlocks during quick inference loops.
2. **Left-Join Template Alignment**:
   - Loads `sample_submission.csv` (resolved relative to `--data-dir` unless an absolute path is given; falls back to `<data_dir>/test.csv` if `sample_submission.csv` is absent).
   - Casts `id` to `str` on both DataFrames and drops any existing placeholder `label` column from the template.
   - Performs `pd.merge(sub_df, pred_df, on='id', how='left')`, preserving the exact `142,818`-row ordering required by Kaggle.
3. **Zero-Padding & Fixed-Point Export (`%.6f`)**:
   - Identifies `missing_mask = final_sub['label'].isna()` (`134,997` rows in the local public test setting).
   - Explicitly casts `final_sub['label'] = final_sub['label'].astype('float64')` to prevent Pandas/NumPy dtype assignment errors when mixing `float32` model outputs with `0.0`.
   - Fills `final_sub.loc[missing_mask, 'label'] = 0.0`.
   - Exports using `to_csv(cfg.output_path, index=False, float_format='%.6f')`, guaranteeing fixed-point decimals (`0.000000`, `0.115540`, etc.) with zero scientific notation (`1e-05`).

> **Evolution from Notebook Submissions**: Early notebook cells (Cells 12 & 19) initially filled missing private IDs with `np.random.uniform(0.0, 1.0)` (`submission.csv` had `142,811` non-zero values). Cell 20 introduced `float_format='%.6f'`, Cell 21 replaced all `134,997` non-local IDs with exact `0.000000` (`final_submission.csv`), and `src/infer_deepsets.py` codified this clean zero-padding protocol directly into the production inference pipeline (`deep_sets_submission.csv`).

---

## 3. Tracked Submission, Local Feature Caches & Ignored Artifacts

Raw images (`train/*`, `test/*`), `.pth` model checkpoints (`checkpoints/`, `*.pth` — **not committed** to Git; reproducible locally via `python src/train_deepsets.py`), large `.npy` feature caches, and auxiliary CSVs remain excluded via [`.gitignore`](../.gitignore). Only the submitted Kaggle entry ([`submission.csv`](../submission.csv), via `!submission.csv`) and the dataset directory placeholders ([`train/README.md`](../train/README.md), [`test/README.md`](../test/README.md)) are tracked in Git.

### 3.1 `.npy` Feature Cache Artifacts (Ignored)

| Filename | Shape | Dtype | Size on Disk | Producer | Consumers | Contents |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `train_features.npy` | `(69352, 768)` | `float32` | 213,049,472 B (~203.2 MB) | `eda.ipynb` Cell 10 | `eda.ipynb` Cell 11 | Frozen `vit_base_patch16_224` `[CLS]` tokens for all `train.csv` rows |
| `train_labels.npy` | `(69352,)` | `int64` | 554,944 B (~542 KB) | `eda.ipynb` Cell 10 | `eda.ipynb` Cell 11 | Aligned binary authenticity labels (`0` / `1`) |
| `aide_train_features.npy` | `(69352, 3072)` | `float32` | 852,197,504 B (~812.7 MB) | `eda.ipynb` Cell 17 | `eda.ipynb` Cells 18 & 22 | Concatenated AIDE `[f_patch (2048) \|\| f_semantic (1024)]` features |
| `aide_train_labels.npy` | `(69352,)` | `int64` | 554,944 B (~542 KB) | `eda.ipynb` Cell 17 | `eda.ipynb` Cells 18 & 22 | Aligned binary authenticity labels (`0` / `1`) |

### 3.2 Tracked Kaggle Submission (`submission.csv`) & Local Submission CSVs

The submitted Kaggle entry is tracked at repository root as [`submission.csv`](../submission.csv) (`6,141,184` bytes / ~`5.86 MB`), verified directly on disk:

| Metric | Verified Value (`submission.csv`) |
| :--- | :--- |
| **Rows x Columns** | `142,818` rows x `2` columns (`id`, `label`), `0` nulls, `142,818` unique IDs (exact 1:1 order match with `sample_submission.csv`) |
| **Formatting** | Fixed-point 6 decimals (`%.6f`), zero scientific notation |
| **Min / Max** | `0.000000` / `1.000000` |
| **Mean / Std / Median** | `0.496885` / `0.299355` / `0.495732` (`Q25 = 0.235170`, `Q75 = 0.757499`, `Q90 = 0.913592`, `Q99 = 0.999783`) |
| **Exact Zeros (`label == 0.0`)** | `7` rows (`0.0049%`) |
| **Non-Zero (`label > 0.0`)** | `142,811` rows (`99.9951%`, non-zero mean `0.496910`) |
| **Predicted `>= 0.5`** | `70,838` rows (`49.6002%`) |
| **Public `test/` Subset (`7,821` IDs)** | Exact match with 5-fold AIDE ensemble (`final_submission.csv`): `min=0.000000`, `max=1.000000`, `mean=0.452286`, `median=0.247605`, `7` zeros, `3,293` `>= 0.5` |
| **Private / Non-Local Subset (`134,997` IDs)** | `Uniform(0, 1)` placeholder fill (`eda.ipynb` Cells 19–20): `min=0.000006`, `max=0.999992`, `mean=0.499469`, `median=0.500313`, `0` zeros |

First 5 rows of [`submission.csv`](../submission.csv):

```csv
id,label
0009cd06cf8c426789aa58b2b05c60d2,0.000012
000c9f83f98c4babac3f030df5300a8e,0.128565
00102eb7a93f4dfca8e3795ff1b12b5f,0.001221
00150ae8ab994f22bb1aa188836a5856,0.193957
0022725516a14f7c93f4e2ddebbb0c58,0.132019
```

Comparison across all submission CSVs in the local workspace:

| Filename | Git Status | Rows | Non-Zero Predictions | Overall / Non-Zero Mean | Source Pipeline | Padding Behavior |
| :--- | :--- | ---: | ---: | :---: | :--- | :--- |
| [`submission.csv`](../submission.csv) | **Tracked** | 142,818 | 142,811 | `0.496885` / `0.496910` | `eda.ipynb` Cells 19–20 (Kaggle entry) | 5-fold AIDE on `7,821` public test IDs + `Uniform(0, 1)` fill (`%.6f`) |
| `submission_fixed.csv` | Ignored | 142,818 | 142,811 | `0.496885` / `0.496910` | `eda.ipynb` Cell 20 (byte-identical copy) | Same as `submission.csv` |
| `final_submission.csv` | Ignored | 142,818 | 7,814 | `0.024768` / `0.452691` | `eda.ipynb` Cells 19–21 (AIDE 5-fold) | `0.000000` for `134,997` missing IDs (`%.6f`); 7 local test predictions rounded to `0.000000` |
| `calibrated_submission.csv` | Ignored | 142,818 | 5,957 | `0.024430` / `0.585695` | `eda.ipynb` Cell 22 (Isotonic AIDE) | Isotonic step function mapped ~1,857 lowest-confidence predictions to `0.000000` |
| `deep_sets_submission.csv` | Ignored | 142,818 | 7,821 | `0.025992` / `0.474633` | `src/infer_deepsets.py` | `0.000000` for `134,997` missing IDs (`%.6f`) |

---

## Related Documentation

- **System Architecture & Tensor Shapes**: [`docs/architecture.md`](architecture.md)
- **Mathematical & Forensic Theory**: [`docs/methodology.md`](methodology.md)
- **Script Walkthrough & 24-Cell Map**: [`docs/code-walkthrough.md`](code-walkthrough.md)
- **Competition Metrics & Results**: [`docs/experiments-and-results.md`](experiments-and-results.md)
