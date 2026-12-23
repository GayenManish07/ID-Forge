# FREUID Public Test Images (`test/`)

This placeholder directory marks where the **FREUID Challenge 2026 (IJCAI-ECAI)** public test images should be placed locally. Raw image files are excluded from Git via [`.gitignore`](../.gitignore) (`test/*` with `!test/README.md`).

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
│   ├── README.md           # Tracked placeholder (see train/README.md)
│   └── *.jpeg              # 69,352 labeled training JPEG images (gitignored)
├── test/
│   ├── README.md           # Tracked placeholder (this file)
│   └── *.jpeg              # 7,821 public test JPEG images (gitignored)
├── train.csv               # 69,352 training rows: id, image_path, label, is_digital, type
└── sample_submission.csv   # 142,818 test IDs: id, label
```

- All **7,821** public test JPEG filename stems (`<id>.jpeg`) match entries in `sample_submission.csv` (`142,818` total test IDs). During local inference, `src/infer_deepsets.py` left-joins predictions onto `sample_submission.csv` and zero-pads the remaining `134,997` private-test IDs to `0.000000`.

---

## Safety & Reproducibility Notes

- **100% Dataloader Safe**: `DeepSetsTestDataset` in [`src/infer_deepsets.py`](../src/infer_deepsets.py) filters files strictly by image extensions `('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')`, so `test/README.md` is automatically ignored during inference.
- **Tracked Submission**: The submitted Kaggle entry is tracked at [`../submission.csv`](../submission.csv) (`142,818` rows, ~5.86 MB).
- **No `.pth` checkpoints committed**: Trained model weights (`checkpoints/*.pth`) are gitignored; train locally via `python src/train_deepsets.py` before running `python src/infer_deepsets.py`.
- **Related docs**: See [`../README.md`](../README.md), [`../train/README.md`](../train/README.md), and [`../docs/data-pipeline.md`](../docs/data-pipeline.md).
