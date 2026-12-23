# Methodology & Theoretical Foundations

This document explains the mathematical, statistical, and forensic principles behind **ID-Forge** — from permutation-invariant **Deep Sets** and adversarial **Gradient Reversal** for cross-domain generalization to the **SRM**, **2D FFT**, **AIDE**, and **Isotonic Calibration** techniques evaluated in [`notebooks/eda.ipynb`](../notebooks/eda.ipynb).

---

## 1. The Core Problem: Domain Shift Across Document Templates

In identity document presentation attack detection (PAD), a classifier trained on a finite set of national templates faces a severe shortcut-learning trap:

- Each country/document template (`GUINEA/DL`, `BENIN/DL`, `MOZAMBIQUE/DL`, `EGYPT/DL`, `MAURITIUS/ID`) has distinct color palettes, guilloché security waves, emblem locations, portrait geometry, typography, and native capture dimensions.
- When `vit_base_patch16_224` features are projected to 2D via PCA-50 + t-SNE (Cells 5–6 of [`notebooks/eda.ipynb`](../notebooks/eda.ipynb)), samples separate cleanly into **country-template islands**, while authentic (`0`) and forged (`1`) documents remain intertwined inside those islands.
- Consequently, standard supervised classifiers memorize template-conditional shortcuts that achieve high in-domain ROC-AUC (e.g., `0.9689` on random 5-fold splits) yet degrade sharply on unseen countries in the FREUID private test set.

ID-Forge attacks this problem directly by combining **structural invariance** (Deep Sets over unordered ViT patches) with **adversarial invariance** (Gradient Reversal over source country labels) under a **zero-template-leakage validation split**.

---

## 2. Deep Sets: Permutation-Invariant Patch Aggregation

### Mathematical Formulation

Following Zaheer et al. (*Deep Sets*, NeurIPS 2017), any permutation-invariant function $f$ operating on a finite set of elements $X = \{x_1, x_2, \dots, x_M\}$ can be universally decomposed as:

$$z = \rho\left(\bigoplus_{i=1}^{M} \phi(x_i)\right)$$

where:

- $x_i \in \mathbb{R}^{768}$ is the $i$-th spatial patch embedding emitted by `vit_base_patch16_224` (`features[:, 1:, :]`, $M = 14 \times 14 = 196$ patches after explicitly dropping the global `[CLS]` token at index `0`).
- $\phi: \mathbb{R}^{768} \rightarrow \mathbb{R}^{512}$ is a shared per-patch MLP (`Linear -> GELU -> LayerNorm -> Linear`) that extracts localized forgery evidence independently from every patch.
- $\bigoplus$ is a symmetric, permutation-invariant aggregation operator across the patch axis (`dim=1`).
- $\rho: \mathbb{R}^{512} \rightarrow \mathbb{R}^{256}$ is a global document MLP (`Linear -> GELU -> LayerNorm -> Linear`) that maps the pooled patch statistics into a compact 256-dimensional document representation `doc_embed`.

### Choice of Pooling Operator (`--pool-type`)

`ViTDeepSets` supports three symmetric pooling operators:

| Pool Mode | Equation | Theoretical & Practical Trade-Off |
| :--- | :--- | :--- |
| **`sum`** *(default)* | $h = \sum_{i=1}^{196} \phi(x_i)$ | Maximally expressive (injective over finite multisets in Deep Sets theory); naturally accumulates localized tampering cues across multiple tampered patches without diluting a small localized splice by $1/196$. |
| **`mean`** | $h = \frac{1}{196} \sum_{i=1}^{196} \phi(x_i)$ | Scale-invariant average over all patches; stabilizes activation magnitudes across different input resolutions (`--image-size`) but can dilute localized single-region edits (e.g., a swapped portrait or altered date field). |
| **`max`** | $h_j = \max_{i \in \{1,\dots,196\}} \phi(x_i)_j$ | Selects the strongest patch anomaly per feature channel; sharp sensitivity to localized tampering, but discards multi-patch global texture consistency. |

### Why Dropping `[CLS]` Alone Is Not Enough

Although discarding `[CLS]` and pooling patches symmetrically prevents the classification head from referencing fixed patch coordinates $(r, c)$, the frozen `vit_base_patch16_224` backbone adds learned 2D positional embeddings before its 12 self-attention blocks. Thus, individual patch tokens $x_i$ still carry indirect global layout context acquired through self-attention. This is precisely why Deep Sets is paired with an **adversarial Gradient Reversal Layer** to explicitly erase residual country-template discriminability from $z$.

---

## 3. Adversarial Domain Invariance via Gradient Reversal Layer (GRL)

### Forward and Backward Mechanics

Following Ganin et al. (*Domain-Adversarial Training of Neural Networks*, JMLR 2016), `src/train_deepsets.py` implements `GradientReversal` as a custom `torch.autograd.Function` inserted between `doc_embed` ($z$) and `template_head`:

$$R_\alpha(z) = z \quad \text{(Forward Pass: identity view)}$$

$$\frac{\partial R_\alpha(z)}{\partial z} = -\alpha I \quad \text{(Backward Pass: sign-flipped, scaled gradient)}$$

During backpropagation:

- `template_head` receives standard gradients and learns to classify which source country (`guinea`, `benin`, or `mozambique`) produced $z$.
- The shared Deep Sets encoder ($\phi, \rho$, and optionally the ViT backbone if `--unfreeze-backbone` is enabled) receives **negated** gradients $-\alpha \nabla_z \mathcal{L}_{\text{CE}}$, pushing $z$ *away* from country-separable regions until `template_head` is driven toward chance performance ($\frac{1}{3}$ accuracy for 3 source countries).

### Dynamic Ganin Schedule for $\alpha(p)$

Applying full adversarial pressure at epoch 0 can destabilize randomly initialized $\phi$ and $\rho$ layers before they have learned meaningful authenticity features. Instead, `src/train_deepsets.py` ramps $\alpha$ smoothly from $0 \rightarrow 1$ at the start of each epoch as a function of training progress $p = \frac{\text{epoch}}{\text{epochs}}$ (with `epoch` 0-indexed from `0` to `epochs - 1`):

$$\alpha(p) = \frac{2}{1 + e^{-10p}} - 1$$

For the default `epochs = 30`, the schedule progresses as follows:

| Epoch (1-indexed) | Progress $p = \text{epoch}/30$ | GRL Strength $\alpha(p)$ | Training Phase |
| :---: | :---: | :---: | :--- |
| Epoch 1 (`epoch=0`) | `0.000` | `0.0000` | Pure authenticity warmup (zero adversarial reversal) |
| Epoch 4 (`epoch=3`) | `0.100` | `0.4621` | Rapidly increasing domain confusion pressure |
| Epoch 7 (`epoch=6`) | `0.200` | `0.7616` | Strong adversarial regularization |
| Epoch 10 (`epoch=9`) | `0.300` | `0.9051` | Near-saturation regime |
| Epoch 16 (`epoch=15`) | `0.500` | `0.9866` | Full domain invariance equilibrium |
| Epoch 30 (`epoch=29`) | `0.967` | `0.9999` | Asymptotic limit ($\alpha \rightarrow 1$) |

### Joint Adversarial Loss Objective

Implemented in `AdversarialDeepSetsLoss`, the combined training loss is:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\hat{y}_{\text{forgery}}, y_{\text{forgery}}) + \lambda_{\text{template}} \cdot \mathcal{L}_{\text{CE}}(\hat{y}_{\text{template}}, y_{\text{template}})$$

where:

- $\mathcal{L}_{\text{BCE}}$ is `nn.BCEWithLogitsLoss()` over scalar binary forgery logits (`0` = bona-fide, `1` = fraudulent).
- $\mathcal{L}_{\text{CE}}$ is `nn.CrossEntropyLoss()` over the $K = 3$ source template logits.
- $\lambda_{\text{template}} = 1.0$ (configurable via `--lambda-template`) weights the domain-discrimination loss relative to forgery classification.

Because `GradientReversal` negates the gradient of $\mathcal{L}_{\text{CE}}$ entering $\phi$ and $\rho$, minimizing $\mathcal{L}_{\text{total}}$ solves the single-pass saddle-point minimax game:

$$\min_{\theta_{\phi,\rho},\, \theta_{\text{forgery}}} \; \max_{\theta_{\text{template}}} \; \mathcal{L}_{\text{BCE}}(\theta_{\phi,\rho}, \theta_{\text{forgery}}) - \lambda_{\text{template}} \, \alpha(p) \, \mathcal{L}_{\text{CE}}(\theta_{\phi,\rho}, \theta_{\text{template}})$$

---

## 4. Cross-Domain Split Rationale vs. Exploratory CV Schemes

ID-Forge enforces strict template-disjoint evaluation in its production training pipeline:

| Partition | Country Domains | Templates Included | Samples | Fraud Rate | Non-Digital (`is_digital=False`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Source (Train)** | `guinea`, `benin`, `mozambique` | `GUINEA/DL`, `BENIN/DL`, `MOZAMBIQUE/DL` | 40,123 | 40.18% | 3 |
| **Unseen Target (Val)** | `egypt`, `mauritius` | `EGYPT/DL`, `MAURITIUS/ID` | 29,229 | 45.25% | 17 |

This split is deliberately challenging for three reasons:

1. **Zero Country Overlap**: No image from Egypt or Mauritius is ever seen during training or gradient updates.
2. **Document-Type Shift**: All three source domains are Driver's Licenses (`*/DL`), whereas the target validation split introduces a National Identity Card layout (`MAURITIUS/ID`) alongside an unseen Arabic/English license layout (`EGYPT/DL`).
3. **Capture-Modality Shift**: 17 of the dataset's 20 physical/non-digital captures (`is_digital=False`) reside in the unseen target set (`15` in `MAURITIUS/ID`, `2` in `EGYPT/DL`).

### Comparison with Notebook Validation Schemes

| Scheme | Location | Leakage Risk | What It Measures |
| :--- | :--- | :--- | :--- |
| **Strict Source $\rightarrow$ Target Split** | `src/train_deepsets.py` | None (country-disjoint) | True zero-shot cross-template generalization |
| **`GroupKFold(5)` by `type`** | `eda.ipynb` Cell 3 | None (leave-one-template-out across 5 types) | Out-of-distribution CV across all 5 templates |
| **`StratifiedGroupKFold(5)` on `label_is_digital` grouped by `type`** | `eda.ipynb` Cell 4 | None (template-disjoint + balanced rare non-digital strata) | OOD CV preserving fraud and capture modality ratios |
| **`StratifiedKFold(5)` (random stratified)** | `eda.ipynb` Cells 8, 18, 22, 23 | **In-domain template overlap** | Upper-bound in-domain separability (explains why AIDE reaches `0.9689` CV AUC while unseen-country PAD error remains much harder) |

---

## 5. Digital Forensics & AIDE Theory (`notebooks/eda.ipynb`)

### 5.1 Spatial Rich Model (SRM) High-Pass Noise Residuals

Natural document semantics (portraits, text, flags, backgrounds) dominate low-to-mid spatial frequencies, whereas digital tampering and generative synthesis leave faint footprints in high-frequency pixel-neighborhood residuals. `notebooks/eda.ipynb` applies two fixed non-trainable SRM filter banks:

1. **3-Kernel 3×3 SRM Filter Bank (`SRMFilterBank`, Cell 1)** — applied across 3 channels via `Conv2d(3, 3, kernel_size=3, padding=1, bias=False)` to suppress smooth structure before 2D FFT analysis:
   $$q_1 = \frac{1}{4}\begin{bmatrix}-1 & 2 & -1 \\ 2 & -4 & 2 \\ -1 & 2 & -1\end{bmatrix}, \quad q_2 = \frac{1}{4}\begin{bmatrix}1 & 2 & 1 \\ -2 & -4 & -2 \\ 1 & 2 & 1\end{bmatrix}, \quad q_3 = \frac{1}{4}\begin{bmatrix}-1 & 2 & -1 \\ 2 & -4 & 2 \\ 0 & 0 & 0\end{bmatrix}$$
2. **Standard 5×5 Third-Order SRM High-Pass Filter (`SRMFilter`, Cells 17 & 23)** — applied depthwise (`groups=3`, `padding=2`) inside the AIDE noise branch:
   $$K_{\text{SRM5}} = \frac{1}{12}\begin{bmatrix}-1 & 2 & -2 & 2 & -1 \\ 2 & -6 & 8 & -6 & 2 \\ -2 & 8 & -12 & 8 & -2 \\ 2 & -6 & 8 & -6 & 2 \\ -1 & 2 & -2 & 2 & -1\end{bmatrix}$$

Both kernels sum to zero, annihilating constant intensity regions and isolating second/third-order local noise residuals.

### 5.2 2D FFT Spectral Signatures & Radial Power Spectrum

Given the channel-averaged SRM residual $R(x, y)$ of a $512 \times 512$ document (Cell 1), the centered 2D log-magnitude spectrum is:

$$M(u, v) = 20 \log\left(|\mathcal{F}_{\text{shift}}\{R\}(u, v)| + 10^{-8}\right)$$

Three global spectral descriptors are extracted across 20,000 balanced samples (`10,000` real, `10,000` fake):

- **Peak-to-Mean Ratio (PMR)**: $\text{PMR} = \frac{\max_{u,v} M(u, v)}{\bar{M} + 10^{-8}}$, sensitive to periodic GAN/upsampling grid spikes.
- **Spectral Variance**: $\text{Var}(M)$, measuring global frequency energy dispersion.
- **1D Radial Power Spectrum**: azimuthal average of $M(u, v)$ grouped into integer concentric frequency rings $r = \lfloor \sqrt{(u - c_u)^2 + (v - c_v)^2} \rfloor$.

**Key Experimental Insight**: Across 20,000 FREUID documents, the global 1D radial curves of real and fake documents almost completely overlap, while PMR and Spectral Variance KDEs exhibit **multimodal peaks driven by document template security patterns** (e.g., periodic guilloché lines) rather than clean real/fake separation. This empirically justifies moving from global frequency statistics to **localized patch-level analysis** (AIDE & `ViTDeepSets`).

### 5.3 Spatial Micro-Forensics (Cells 14–16)

To inspect localized forgery artifacts qualitatively on matched real/fake pairs (`EGYPT/DL`):

- **Laplacian Gradient Map (`cv2.Laplacian(..., CV_64F)`)**: Computes the discrete second spatial derivative $\nabla^2 I$ to highlight abrupt sharpness discontinuities caused by splicing or cut-and-paste edits.
- **Median-Blur Noise Residual + CLAHE**: Computes $|I_{\text{gray}} - \text{MedianBlur}_k(I_{\text{gray}})|$ ($k=5$ in Cells 14–15; $k=7$ + CLAHE `clipLimit=5.0` mapped to `INFERNO` in Cell 16) to expose local sensor-noise variance mismatches inside AI-morphed portrait or text zones.
- **Amplified `YCrCb` `Cr` Chrominance**: Converts RGB to `YCrCb`, isolates the red-difference chrominance channel `Cr`, and applies CLAHE (`clipLimit=4.0`, `JET` colormap) to reveal subtle color-bleeding artifacts left by generative models and JPEG chroma subsampling.

### 5.4 AIDE Dual-Stream Frequency-Ranked Patch Selection (Cells 17–23)

Adapted from Yan et al. (*A Sanity Check for AI-generated Image Detection*, ICLR 2025), the AIDE branch solves the limitation of global FFT averaging by ranking every non-overlapping $32 \times 32$ patch inside a $512 \times 512$ image ($N = 256$ patches) according to its **outer-ring high-frequency 2D FFT energy**:

$$S_n = \sum_{(u,v):\, \sqrt{(u-16)^2 + (v-16)^2} > 8} \log\left(|\mathcal{F}_{\text{shift}}\{P_n\}(u, v)| + 10^{-5}\right)$$

Selecting the **Top-2 highest-frequency patches** (complex edges/text where splicing & resampling artifacts cluster) and **Top-2 lowest-frequency patches** (smooth regions where generative noise floor discrepancies are easiest to see), upscaling them to $256 \times 256$, filtering through the $5 \times 5$ `SRMFilter`, and encoding with `ResNet-50` yields a 2048-d forensic noise descriptor $f_{\text{patch}} = \frac{1}{2}(f_{\text{low}} + f_{\text{high}})$. Concatenating this with the 1024-d global `ConvNeXt-Base` descriptor $f_{\text{semantic}}$ captures both pixel-level noise forensics and semantic layout anomalies.

### 5.5 Probability Calibration via Isotonic Regression (Cell 22)

Neural network classifiers trained with `BCEWithLogitsLoss` often produce well-ranked logits (high ROC-AUC) whose sigmoid outputs are miscalibrated in the extreme tails ($p \approx 0.01$ or $p \approx 0.99$). Because biometric PAD metrics such as **APCER @ 1% BPCER** operate at a strict 1% false-positive tail threshold, post-hoc calibration is critical:

- Cell 22 generates clean 5-fold out-of-fold (OOF) AIDE probabilities (selecting each fold's best checkpoint by **minimum validation BCE loss** rather than ROC-AUC).
- It fits a non-parametric monotonic step function $\hat{p}_{\text{cal}} = g(\hat{p}_{\text{raw}})$ using `IsotonicRegression(out_of_bounds='clip')` on `(oof_preds, y)`.
- When transforming `final_submission.csv`, calibration is applied strictly to `valid_mask = sub_df['label'] > 0.0` so that the `134,997` zero-padded placeholder IDs remain fixed at `0.000000`.

---

## Related Documentation

- **System Architecture & Tensor Shapes**: [`docs/architecture.md`](architecture.md)
- **Dataset Statistics & Preprocessing**: [`docs/data-pipeline.md`](data-pipeline.md)
- **Code & Notebook Walkthrough**: [`docs/code-walkthrough.md`](code-walkthrough.md)
- **Metrics, Leaderboard & Visual Findings**: [`docs/experiments-and-results.md`](experiments-and-results.md)
