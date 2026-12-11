# LungMask-XAI-CXR

### Three-class chest X-ray classification with exploratory lung-mask explainability

> **Disclaimer.** This is a research and coursework project. It is **not a medical device** and must not be used for clinical diagnosis or treatment decisions.

> **Current scope.** The active study is a three-class **Normal / Bacterial / Viral** chest X-ray classifier trained on the Kaggle Chest X-Ray Pneumonia dataset. The earlier COVID-QU-Ex/RSNA notes have been retired. The Methods and Results drafts are in [`paper/methodology.md`](paper/methodology.md) and [`paper/results.md`](paper/results.md).

---

## 1. Objective

Build and evaluate a leakage-safe three-class chest X-ray classifier and assess, in an exploratory way, whether Grad-CAM explanations fall inside the lung field.

The three classes are:

```text
0 = Normal
1 = Bacterial
2 = Viral
```

## 2. Dataset and split

Source: [Chest X-Ray Pneumonia Dataset](https://www.kaggle.com/datasets/divyam6969/chest-xray-pneumonia-dataset) (`divyam6969/chest-xray-pneumonia-dataset`).

The adopted manifest is:

```text
data/manifest_pneumonia_split.csv
```

The split is group-aware and leakage-safe, with a fixed **70 / 15 / 15** partition:

| Split | Normal | Bacterial | Viral | Total |
|---|---:|---:|---:|---:|
| Training | 948 | 1,706 | 938 | 3,592 |
| Validation | 208 | 369 | 202 | 779 |
| Test | 185 | 455 | 205 | 845 |
| **Total** | **1,341** | **2,530** | **1,345** | **5,216** |

The 845-image test set is an **internal held-out set**, not external validation. No patient group crosses splits.

## 3. Models and primary protocol

Primary models:

| Model | Family | Parameters (M) |
|---|---|---:|
| ConvNeXtV2-Tiny | CNN | 27.87 |
| MaxViT-Tiny | Hybrid CNN-transformer | 30.41 |
| DeiT III-Small | Transformer | 21.68 |
| MobileNetV4-Conv-Small | Lightweight CNN | 2.50 |

Primary protocol:

- Input: **224 × 224**
- Optimizer: **AdamW**
- Learning rate: **1e-4**
- Weight decay: **0.05**
- Loss: cross-entropy with label smoothing **0.1**
- Maximum epochs: **10**
- Early-stopping patience: **3**
- Checkpoint selection: **validation macro-F1**
- Test-time augmentation: **none**
- Seeds: **42, 123, 2024**

## 4. Internal test results

Mean ± standard deviation across three seeds on the 845-image internal test set:

| Model | Accuracy | Macro-F1 | Macro-AUC | Inference (ms/image) |
|---|---:|---:|---:|---:|
| **ConvNeXtV2-Tiny** | **0.8339 ± 0.0060** | **0.8309 ± 0.0093** | **0.9320 ± 0.0043** | 5.72 |
| MaxViT-Tiny | 0.8276 ± 0.0072 | 0.8305 ± 0.0015 | 0.9263 ± 0.0046 | 7.96 |
| DeiT III-Small | 0.8174 ± 0.0138 | 0.8214 ± 0.0054 | 0.9281 ± 0.0012 | 3.78 |
| MobileNetV4-Conv-Small | 0.7890 ± 0.0042 | 0.7752 ± 0.0100 | 0.8971 ± 0.0021 | 0.43 |

ConvNeXtV2-Tiny had the highest mean macro-F1, but MaxViT-Tiny was effectively tied and more stable across seeds.

Per-class F1 for ConvNeXtV2-Tiny:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 0.9467 ± 0.0194 | 0.9856 ± 0.0062 | 0.9656 ± 0.0091 |
| Bacterial | 0.8560 ± 0.0134 | 0.8432 ± 0.0125 | 0.8494 ± 0.0037 |
| Viral | 0.6798 ± 0.0018 | 0.6764 ± 0.0489 | 0.6775 ± 0.0239 |

The main error mode is **Bacterial ↔ Viral confusion**, not Normal ↔ Pneumonia confusion.

### Exploratory ensemble

A three-model ensemble was also evaluated: **ConvNeXtV2-Tiny + MaxViT-Tiny + DeiT III-Small**. It averages the class probabilities of the three models, with horizontal-flip averaging at test time. On the internal test set the exploratory ensemble reached **0.8414 accuracy** and **0.8451 macro-F1**. These values come from the exploratory checkpoints and are reported separately from the primary three-seed means above. The ensemble covers 3 of the 4 architecture families and is not part of the main four-architecture comparison.

Full tables and figures:

```text
outputs/transfer_pneumonia/analysis/
```

## 5. Exploratory pseudo-mask XAI

The dataset has **no ground-truth lung masks**. A small exploratory analysis was therefore run on nine image samples from BDCXR-3257 (three per class). Grad-CAM was computed for the predicted class, and a pseudo-lung mask was generated with **CLAHE + Otsu thresholding + largest contour**.

The inside-lung energy fraction is

\[
E_{\text{in}} = \frac{\sum_{i,j}\max(H_{ij},0)\,M_{ij}}{\sum_{i,j}\max(H_{ij},0)}.
\]

Exploratory summary:

| Group | Mean \(E_{\text{in}}\) | SD | n |
|---|---:|---:|---:|
| Predicted Normal | 0.7773 | 0.1517 | 5 |
| Predicted Bacterial | 0.6526 | 0.1430 | 2 |
| Predicted Viral | 0.5537 | 0.0759 | 2 |
| Correct prediction | 0.6793 | 0.1785 | 6 |
| Incorrect prediction | 0.7412 | 0.1195 | 3 |

These values are descriptive only. The pseudo-masks are not expert annotations and the sample is too small for firm conclusions.

Outputs:

```text
outputs/pseudo_mask_xai/
├── pseudo_mask_xai_results.csv
├── pseudo_mask_xai_summary.csv
├── pseudo_mask_xai_summary.md
├── fig_e_in_summary.png
└── xai_*.png             # five representative examples
```

## 6. Repository structure

```text
LungMask-XAI-CXR/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── manifest_pneumonia_split.csv
│   └── split_pneumonia.csv                 # source split for the manifest
├── kaggle/
│   ├── full_3seed_training.ipynb
│   └── README.md
├── outputs/
│   ├── transfer_pneumonia/
│   │   ├── results_classifiers.csv
│   │   ├── results_classifiers_runs.csv
│   │   ├── results_*.json
│   │   ├── history_*.csv
│   │   └── analysis/
│   └── pseudo_mask_xai/
├── paper/
│   ├── methodology.md
│   └── results.md
├── src/
│   ├── dataset.py
│   ├── ensemble.py                  # probability-averaging ensemble inference
│   ├── inference.py
│   └── report_pdf.py
├── train_classifier.py
├── verify_manifest.py
├── preprocess_kaggle.py
├── convert_split_to_manifest.py
├── analyze_3seed_results.py
├── analyze_pseudo_mask_xai.py
├── app.py
├── ensemble_inference.py            # command-line ensemble helper
├── xai_inference.py                 # optional command-line XAI helper
├── check_models.py                  # checkpoint/accuracy check
├── check_app.py                     # app-pipeline accuracy check
├── diagnose.py                      # training-vs-app preprocessing check
└── models/
    ├── README.md
    └── PUT_CHECKPOINTS_HERE.txt
```

## 7. ExplainCXR app

ExplainCXR is the Streamlit interface for single-image classification. It lets
you upload a chest X-ray and get:

- the predicted class and probabilities for Normal, Bacterial, and Viral;
- a plain-language explanation of the result;
- a downloadable PDF report with the image, probabilities, and explanation text.

When all three member checkpoints are present, the model dropdown also offers an
**ensemble** option. The ensemble averages the class probabilities of
ConvNeXtV2-Tiny, MaxViT-Tiny and DeiT III-Small, with horizontal-flip averaging
at test time. The exploratory ensemble reached **0.8414 accuracy** and
**0.8451 macro-F1** in the paper. The app does not show Grad-CAM or lung-mask
views in this version; the exploratory XAI code remains available as a separate
command-line helper.

Run it from the project folder:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

### Add model checkpoints

The app loads checkpoints from the `models/` folder and hides any model whose
checkpoint is missing. Add one or more individual checkpoints, or all three
ensemble members:

```text
models/
├── best_convnextv2_tiny.pt
├── best_maxvit_tiny_tf_224.pt
├── best_deit3_small_patch16_224.pt
└── best_mobilenetv4_conv_small.pt
```

The ensemble option appears only when ConvNeXtV2-Tiny, MaxViT-Tiny and DeiT
III-Small are all present. The app defaults to the ensemble when it is available,
otherwise to ConvNeXtV2-Tiny. Filenames only need to contain the model name; see
`models/README.md`. Checkpoints are not stored in this repository because model
weights are excluded. If you trained in Kaggle, download the `best_*.pt` files
from `/kaggle/working/outputs/transfer_pneumonia/`.

The model dropdown shows the expected performance. The app uses the same
grayscale conversion, 224 × 224 resize, and ImageNet normalization as training.
It rejects non-image files and images smaller than 100 × 100 px.

There is also an ensemble command-line mode:

```powershell
python ensemble_inference.py --image path\to\xray.jpg
```

Use explicit checkpoints when the files are outside `models/`:

```powershell
python ensemble_inference.py --image path\to\xray.jpg `
  --checkpoint convnextv2_tiny=path\to\convnextv2.pt `
  --checkpoint maxvit_tiny_tf_224=path\to\maxvit.pt `
  --checkpoint deit3_small_patch16_224=path\to\deit.pt
```

The XAI research helper remains separate:

```powershell
python xai_inference.py `
  --image path\to\xray.jpg `
  --checkpoint path\to\best_convnextv2_tiny.pt `
  --architecture convnextv2_tiny `
  --out outputs\xai_single.png
```

The explanation is exploratory. The XAI helper's pseudo-mask is generated with
CLAHE + Otsu + the largest contours and is **not** an expert lung annotation.

### Development checks

With local checkpoints and the dataset present:

```powershell
python check_models.py   # list detected checkpoints and sample accuracy
python check_app.py      # compare the app pipeline with the paper accuracy
python diagnose.py       # compare training and app preprocessing
```

## 8. Reproducibility

The full three-seed training run is configured in:

```text
kaggle/full_3seed_training.ipynb
```

Upload and run instructions are in:

```text
kaggle/README.md
```

The notebook uses the raw Kaggle dataset plus a code bundle containing:

```text
train_classifier.py
verify_manifest.py
preprocess_kaggle.py
src/dataset.py
data/manifest_pneumonia_split.csv
```

The primary run requires a GPU. The local machine used for development had no CUDA device, so training was run on Kaggle.

## 9. Regenerating the analysis

After the Kaggle results are downloaded into `outputs/transfer_pneumonia/`:

```bash
python analyze_3seed_results.py
python analyze_pseudo_mask_xai.py
```

This rebuilds the tables and figures under:

```text
outputs/transfer_pneumonia/analysis/
outputs/pseudo_mask_xai/
```

## 10. Limitations

1. **Internal test set only.** The classification results are not external validation.
2. **Image-level labels.** Labels were used as provided; no independent radiological adjudication was performed.
3. **Approximate patient grouping.** Filename-derived proxy keys were used because explicit patient identifiers were unavailable.
4. **Class imbalance.** Bacterial images are over-represented, especially in the test set.
5. **No ground-truth lung masks.** The XAI analysis uses pseudo-masks and is exploratory only.
6. **No calibration or clinical-utility analysis.**
7. **Three seeds only.** Seed variability is descriptive; it is not sufficient for strong inferential claims.

## 11. Data and code availability

The chest radiograph dataset is publicly available through Kaggle. Raw images, preprocessed copies, and model weights are not redistributed in this repository. The manifest, split file, training/evaluation code, paper drafts, and result tables/figures are included.

## 12. Status

- [x] Leakage-safe manifest and split
- [x] Primary 3-seed training and internal evaluation
- [x] Paper-ready results tables and figures
- [x] Exploratory pseudo-mask XAI
- [x] Ensemble inference code (ConvNeXtV2-Tiny + MaxViT-Tiny + DeiT III-Small)
- [x] ExplainCXR Streamlit classification app with PDF report
- [ ] XAI views inside the app (separate research code exists)
- [ ] Full manuscript (Introduction, Related Work, Discussion, Conclusion, Abstract)
- [ ] External validation of classification performance
- [ ] Expert-annotated lung masks for definitive XAI evaluation
