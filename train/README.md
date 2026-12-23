# FREUID Training Images (`train/`)

This placeholder directory marks where the **FREUID Challenge 2026 (IJCAI-ECAI)** training images should be placed locally. Raw image files are excluded from Git via [`.gitignore`](../.gitignore) (`train/*` with `!train/README.md`).

---

## Download the Dataset from Kaggle

- **Competition Data Page**: [https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai/data)
- **Competition Overview**: [https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai](https://www.kaggle.com/competitions/the-freuid-challenge-2026-ijcai-ecai)

Accept the competition rules on Kaggle, configure your [Kaggle API credentials](https://www.kaggle.com/docs/api), and download + extract the archive from the repository root:

```bash
kaggle competitions download -c the-freuid-challenge-2026-ijcai-ecai
unzip the-freuid-challenge-2026-ijcai-ecai.zip -d .
```

---

## Expected File Placement

After extraction at the repository root (`ID-Forge/`), the local workspace should contain:

```text
ID-Forge/
├── train/
│   ├── README.md           # Tracked placeholder (this file)
│   └── *.jpeg              # 69,352 labeled training JPEG images (gitignored)
├── test/
│   ├── README.md           # Tracked placeholder (see test/README.md)
│   └── *.jpeg              # 7,821 public test JPEG images (gitignored)
├── train.csv               # 69,352 training rows: id, image_path, label, is_digital, type
└── sample_submission.csv   # 142,818 test IDs: id, label
```

### Training Split Breakdown (`69,352` Images)

| Template (`type`) | Bona-fide (`0`) | Fraudulent (`1`) | Total Images | Role in `src/train_deepsets.py` |
| :--- | ---: | ---: | ---: | :--- |
| `GUINEA/DL` | 8,001 | 5,388 | 13,389 | Source (Train) |
| `BENIN/DL` | 8,001 | 5,368 | 13,369 | Source (Train) |
| `MOZAMBIQUE/DL` | 8,001 | 5,364 | 13,365 | Source (Train) |
| `EGYPT/DL` | 8,000 | 7,867 | 15,867 | Unseen Target (Val) |
| `MAURITIUS/ID` | 8,002 | 5,360 | 13,362 | Unseen Target (Val) |
| **Total** | **40,005** | **29,347** | **69,352** | **40,123 Train / 29,229 Val** |

---

## Safety & Reproducibility Notes

- **Dataloader safety**: `CrossDomainIDDataset` in [`src/train_deepsets.py`](../src/train_deepsets.py) resolves training images directly from the `image_path` column in `train.csv` (`train/<id>.jpeg`), so `train/README.md` is never opened by the loader.
- **No `.pth` checkpoints committed**: Trained weights (`checkpoints/*.pth`) are gitignored and can be reproduced locally by running `python src/train_deepsets.py`.
- **Related docs**: See [`../README.md`](../README.md), [`../test/README.md`](../test/README.md), and [`../docs/data-pipeline.md`](../docs/data-pipeline.md).
