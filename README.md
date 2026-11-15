<div align="center">

# LungMask-XAI-CXR

### Chest X-ray classification with lung-mask-verified explainability

![Status](https://img.shields.io/badge/status-work%20in%20progress-orange)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-red)
![Dataset](https://img.shields.io/badge/dataset-COVID--QU--Ex-informational)
![Best accuracy](https://img.shields.io/badge/best%20mean%20test%20accuracy-96.62%25-brightgreen)

[Abstract](#1-abstract) &nbsp;·&nbsp; [System](#3-system-overview) &nbsp;·&nbsp; [Dataset](#4-dataset) &nbsp;·&nbsp; [File reference](#6-file-reference-what-each-file-does) &nbsp;·&nbsp; [Setup](#8-installation-and-local-setup) &nbsp;·&nbsp; [Results](#10-results) &nbsp;·&nbsp; [Roadmap](#11-project-status-and-roadmap)

</div>

---

> **Disclaimer.** This is a research and coursework project. It is **not a medical device** and must not be used for real diagnosis or treatment decisions.

---

## Table of contents
1. [Abstract](#1-abstract)
2. [Objectives and contributions](#2-objectives-and-contributions)
3. [System overview](#3-system-overview)
4. [Dataset](#4-dataset)
5. [Repository structure](#5-repository-structure)
6. [File reference (what each file does)](#6-file-reference-what-each-file-does)
7. [Data preparation and preprocessing](#7-data-preparation-and-preprocessing)
8. [Installation and local setup](#8-installation-and-local-setup)
9. [Training on Kaggle](#9-training-on-kaggle)
10. [Results](#10-results)
11. [Project status and roadmap](#11-project-status-and-roadmap)
12. [Limitations](#12-limitations)
13. [Related work](#13-related-work)
14. [Contributing](#14-contributing)
15. [Acknowledgements](#15-acknowledgements)
16. [Future work](#16-future-work)

---

## 1. Abstract

We classify chest X-rays into **COVID-19**, **Non-COVID pneumonia** and **Normal** using well-known ImageNet-pretrained architectures (ResNet50, DenseNet201, MaxViT and MobileNetV2, plus an earlier ConvNeXt-Tiny baseline), and we go beyond accuracy: we test whether the model actually looks at the lungs. The COVID-QU-Ex dataset ships ground-truth lung masks (and infection masks for part of the data), which lets us **measure** how much of an explanation heatmap lies inside the lungs, instead of judging heatmaps by eye. The long-term goal is a usable tool in which a user uploads an X-ray and receives a prediction, the lung outline, the infected regions and a heatmap, together with a reliability check.

## 2. Objectives and contributions

| # | Objective | Status |
|---|---|---|
| O1 | Build a clean, reproducible data pipeline for COVID-QU-Ex | Done |
| O2 | Train and compare modern classifiers (ResNet50, DenseNet201, MaxViT, MobileNetV2) | Done - 4 models x 3 seeds; best mean 96.62% (MaxViT-Tiny) |
| O3 | Train lung and infection segmentation models | Planned |
| O4 | Compare several explanation methods (Grad-CAM, Score-CAM, others) on the same model | In progress - `heatmap_lung_check.py` supports Grad-CAM, Grad-CAM++ and Score-CAM |
| O5 | Quantify explanations: fraction of heatmap energy inside the lung mask, and overlap with the infection mask (COVID-19 only) | In progress - lung-mask energy fraction implemented; Kaggle run pending |
| O6 | Test for image-source shortcuts (full image vs. lung-masked image) | Planned |
| O7 | Deliver a small web app | Planned |

The gaps we address, as we read the two reference papers (our own reading, not claims by the authors): explanations are judged only visually; only one explanation method per paper; the provided lung masks are not used to verify explanations; no outside test; no usable tool.

## 3. System overview

```mermaid
flowchart LR
    A[Chest X-ray] --> B[Preprocessing]
    B --> C[Classifier]
    B --> D[Lung segmentation]
    B --> E[Infection segmentation]
    C --> P[Prediction + confidence]
    C --> F[Explanation heatmaps]
    F --> G[Lung-overlap check]
    D --> G
    E --> G
    G --> R[Reliability report]
```

| Stage | What it does | Status |
|---|---|---|
| Preprocessing | Resize to 224x224, 3 channels, ImageNet normalization, light augmentation (training only) | Implemented |
| Classifier | Predicts COVID-19 / Non-COVID / Normal with a confidence value | Implemented and compared (ResNet50, DenseNet201, MaxViT, MobileNetV2; 3 seeds each) |
| Lung segmentation | Draws the lung area on the X-ray | Planned |
| Infection segmentation | Marks infected regions and reports the share of lung affected (reliable for COVID-19 only) | Planned |
| Explanation | Heatmaps showing where the classifier looked | Implemented (`heatmap_lung_check.py`); Kaggle run pending |
| Lung-overlap check | Share of heatmap inside the lungs; warns when it is low | Planned |
| Web app | Upload, predict, show all outputs | Planned |

## 4. Dataset

**COVID-QU-Ex** (Qatar University and University of Dhaka) - https://www.kaggle.com/datasets/anasmohammedtahir/covidqu. Please read the Kaggle page for license and terms.

- 33,920 chest X-rays, 256x256 grayscale PNG: COVID-19 (11,956), Non-COVID pneumonia (11,263), Normal (10,701).
- **Lung Segmentation Data**: all 33,920 images with lung masks.
- **Infection Segmentation Data**: a subset of 5,826 images with lung masks and infection masks. Every one of these images also exists in the lung part (verified by split, class and file name).

### Official split (kept unchanged)

The dataset ships with a fixed split of about 64% train, 16% validation and 20% test. We keep it, so results stay comparable with the published papers.

| Part | Train | Val | Test | Total |
|---|---|---|---|---|
| `lung_seg` | 21,715 | 5,417 | 6,788 | 33,920 |
| `infection_seg` | 3,728 | 932 | 1,166 | 5,826 |

Per class in `lung_seg` (COVID-19 / Non-COVID / Normal): train 7,658 / 7,208 / 6,849, validation 1,903 / 1,802 / 1,712, test 2,395 / 2,253 / 2,140. Classes are nearly balanced (about 35% / 33% / 31%), so no class weighting is used.

### Folder layout after restructuring

```
data/
├── lung_seg/        {train,val,test}/{COVID-19,Non-COVID,Normal}/{images,lung_masks}
├── infection_seg/   {train,val,test}/{COVID-19,Non-COVID,Normal}/{images,lung_masks,infection_masks}
├── manifest_clean.csv     (in git)  list of all images with a keep flag
└── cleaning_report.csv    (in git)  only flagged rows
```

The images are **not stored in this repository** (size). Only the two CSV files under `data/` are tracked.

### Manifest columns (`manifest_clean.csv`)

| Column | Meaning |
|---|---|
| `dataset` | `lung_seg` or `infection_seg` |
| `split` | `train`, `val` or `test` |
| `class` | `COVID-19`, `Non-COVID` or `Normal` |
| `label` | integer label: 0 = COVID-19, 1 = Non-COVID, 2 = Normal |
| `image` | image path relative to `data/` |
| `lung_mask` | lung mask path relative to `data/` |
| `infection_mask` | infection mask path (empty for `lung_seg`) |
| `issues` | semicolon-separated problems found by `clean_data.py` (empty if none) |
| `keep` | `True` if the row is used for training and evaluation |

## 5. Repository structure

```
LungMask-XAI-CXR/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset.py               preprocessing + CXRDataset
├── preprocess_kaggle.py     Kaggle preprocessing check + example figure
├── train_classifier.py      Phase 1 training, metrics and results table
├── heatmap_lung_check.py    Phase 3/4 heatmap-inside-lung check
├── app/                     web app (planned, empty for now)
├── models/                  trained weights (not tracked, see section 10)
├── outputs/                 figures and result files
├── data/
│   ├── manifest_clean.csv
│   └── cleaning_report.csv
└── src/
    ├── check_data.py
    ├── restructure_data.py
    ├── check_data_deep.py
    ├── make_manifest.py
    ├── check_preprocessing_need.py
    ├── clean_data.py
    └── dataset.py           identical copy of the root dataset.py
```

## 6. File reference (what each file does)

### Scripts in `src/` (in the order they are used)

#### `check_data.py`
Counts the files in every dataset folder.
- **Note:** written for the original nested Kaggle layout. Change its root folder to `data/lung_seg` and `data/infection_seg` to reuse it after restructuring.
- **Run:** `python src/check_data.py`

#### `restructure_data.py`
Flattens the nested Kaggle download: removes the doubled `Infection Segmentation Data/Infection Segmentation Data` folders and the archive folder, lowercases split names, and renames `infection masks` to `infection_masks` and `lung masks` to `lung_masks`. It does a dry run unless `--apply` is given, and it **moves** folders (nothing is copied).
- **Input:** the extracted Kaggle folder
- **Output:** `data/lung_seg/` and `data/infection_seg/`
- **Run:** `python src/restructure_data.py --archive "<folder>" --apply`

#### `check_data_deep.py`
Validates the flattened data:
- every image has a mask with the same file name
- image size and mode (sample of 30 per split and class)
- mask pixel values and empty masks (100 per class)
- identical images shared between splits (MD5 hash)

**Input:** `data/` &nbsp;|&nbsp; **Output:** printed report &nbsp;|&nbsp; **Run:** `python src/check_data_deep.py`

#### `make_manifest.py`
Builds the list of all images with class, label, split and mask paths. It also checks that `infection_seg` is a subset of `lung_seg`, prints the mean lung area per class, and saves a sample figure.
- **Output:** `data/manifest.csv`, `outputs/sample_grid.png`
- **Run:** `python src/make_manifest.py`

#### `check_preprocessing_need.py`
Measures, on 300 training images per class, the pixel range and percentiles, the share of black and white pixels, the noise level (Immerkaer estimate), brightness, contrast and border brightness. It is used to decide which preprocessing steps are really needed.
- **Output:** printed table, `outputs/preprocessing_check.png`, `outputs/preprocessing_check_hist.png`
- **Run:** `python src/check_preprocessing_need.py`

#### `clean_data.py`
Decodes **every** image and mask and flags problems: `corrupt`, `wrong_size`, `wrong_mode`, `blank_image`, `mask_not_binary`, `lung_empty`, `lung_tiny`, `lung_huge`, `duplicate`. Rows with `corrupt`, `wrong_size`, `wrong_mode`, `blank_image`, `lung_empty` or `duplicate` get `keep = False`. **No file is ever deleted.**
- **Output:** `data/manifest_clean.csv`, `data/cleaning_report.csv`
- **Run:** `python src/clean_data.py`

#### `dataset.py`
The PyTorch `Dataset` (`CXRDataset`) and the whole preprocessing pipeline (see section 7). It works locally (`layout="local"`) and on Kaggle (`layout="kaggle"`, original nested folders), and can also return lung and infection masks for evaluation. Running it directly performs a self-test.
- **Input:** `manifest_clean.csv`
- **Output:** tensors; `outputs/preprocess_check.png` (self-test)
- **Run:** `python src/dataset.py`

#### `preprocess_kaggle.py`
Verifies the preprocessing on the Kaggle copy of the data without modifying it. It finds the dataset root and manifest automatically, prints the number of train/val/test images and the class counts, checks the normalized tensor shape and range, and saves `outputs/preprocessing_kaggle.png` with original, CLAHE and augmented examples. No preprocessed images are written to disk; training applies the pipeline on the fly.
- **Input:** Kaggle COVID-QU-Ex + `manifest_clean.csv`
- **Output:** printed report, `outputs/preprocessing_kaggle.png`
- **Run on Kaggle:** `%run /kaggle/input/<code-dataset>/preprocess_kaggle.py`

#### `train_classifier.py` (Phase 1)
Trains and evaluates one or more `timm` classifiers on Kaggle and finds the dataset paths automatically. It loops over models and seeds, uses AdamW, a cosine learning-rate schedule, mixed precision, label smoothing 0.1 and early stopping on the validation selection score (accuracy by default), then evaluates **once** on the test split.
- **Models (default):** `resnet50`, `densenet201`, `maxvit_tiny_tf_224`, `mobilenetv2_100`
- **Seeds (default):** `42, 123, 2024` (3 seeds per model; the results table reports mean +/- std)
- **Fine-tuning modes:** `none` (full fine-tuning), `head` (classifier only), or `gradual` (head -> last stage(s) -> all, at a lower LR). `FREEZE_MODES` accepts a comma-separated list such as `head,gradual`, so one session can run several modes.
- **Options (top of the file or environment variables):** `MODELS`, `SEEDS`, `BATCH`, `EPOCHS`, `LR`, `USE_CLAHE`, `TRAIN_FRACTION`, `FREEZE_MODE`, `FREEZE_MODES`, `FREEZE_EPOCHS`, `GRADUAL_EPOCHS`, `GRADUAL_STAGES`, `SELECT_METRIC`, `PATIENCE`
- **Per-run output:** `best_<TAG>.pt`, `history_<TAG>.csv`, `results_<TAG>.json` (per-class precision/recall/F1, confusion matrix, macro AUC, parameter count, inference time per image, checkpoint path), `curves_<TAG>.png`
- **Aggregate output:** `outputs/results_classifiers_runs.csv` (one row per model/seed) and `outputs/results_classifiers.csv` (mean +/- std over seeds, including the combined Normal <-> Non-COVID error count)
- **Run:** see section 9

`<TAG>` is built from the settings, for example `resnet50_seed42_frac1.0_none`, so runs never overwrite each other. When `SELECT_METRIC` is not `accuracy`, the tag ends with `_sel<metric>` (for example `..._head_selnormal_noncovid`). The test split is touched only once per run, after the best validation epoch is selected. The JSON also stores the two specific error counts (`Normal -> Non-COVID` and `Non-COVID -> Normal`) because that is where most mistakes occur. The aggregate table adds `normal_noncovid_total_mean/std`, and the script prints a `NORMAL <-> NON-COVID FOCUS` table sorted by that count.

The default `SELECT_METRIC=accuracy` reproduces Phase 1. Set `SELECT_METRIC=normal_noncovid` for the error-focused fine-tuning sweep: the checkpoint with the lowest combined Normal <-> Non-COVID validation error count is kept, with accuracy as the tie-breaker. `SELECT_METRIC=macro_f1` is also available. The selection metric is saved in the JSON and in the aggregate table, so accuracy-selected and error-selected runs can coexist in one output folder.

#### `heatmap_lung_check.py` (Phase 3/4)
Loads the best classifier checkpoints and measures whether the explanation heatmaps actually fall inside the lungs. It runs Grad-CAM, Grad-CAM++ and/or Score-CAM, uses the ground-truth lung mask from COVID-QU-Ex, and reports the fraction of non-negative heatmap energy inside the lung mask. Results are split by correct vs wrong predictions and by the two Normal <-> Non-COVID error directions.
- **Input:** `outputs/best_<TAG>.pt` + `results_<TAG>.json` from Phase 1 or the fine-tuning sweep, and the test split with lung masks
- **Options:** `MODELS`, `SEED`, `FREEZE_MODE`, `SELECT_METRIC`, `METHODS` (`gradcam,gradcam++,scorecam`), `MAX_IMAGES` (0 = all), `IMG`, `USE_CLAHE`, `OUT_DIR`, `CHECKPOINT_DIR`
- **Output:** `outputs/heatmap_lung_per_image.csv`, `outputs/heatmap_lung_summary.csv`, `outputs/heatmap_lung_summary.json`, `outputs/heatmap_lung_summary.png`, and `outputs/heatmap_examples_<model>.png`
- **Run on Kaggle:** `%run /kaggle/input/<code-dataset>/heatmap_lung_check.py` (needs `grad-cam`; see section 9)

The script explains the **predicted** class, because the question is where the model looked when it made its decision. Score-CAM is much slower than Grad-CAM; use `MAX_IMAGES` (for example 200) for a first Score-CAM pass.

### Other files

| File | Purpose |
|---|---|
| `requirements.txt` | Python packages for local work. |
| `.gitignore` | Keeps data, the virtual environment and large model files out of git; keeps the two manifest files. |
| `data/manifest_clean.csv` | Master list of all 39,746 image rows with `issues` and `keep` columns. Training reads this file. |
| `data/cleaning_report.csv` | Only the flagged rows (currently 4 rows with `lung_huge`). |
| `outputs/sample_grid.png` | One X-ray per class with lung mask and infection mask overlaid. |
| `outputs/preprocessing_check.png` | Random X-rays per class used to inspect image quality. |
| `outputs/preprocessing_check_hist.png` | Brightness and noise histograms per class. |
| `outputs/preprocess_check.png` | Original vs. CLAHE vs. augmented examples (made by `python src/dataset.py`). |
| `outputs/preprocessing_kaggle.png` | Same check on the Kaggle data (made by `preprocess_kaggle.py`). |
| `outputs/results_classifiers.csv` | Phase 1/fine-tuning summary table: mean +/- std over seeds, selection metric, per-class F1, parameters, inference time, Normal/Non-COVID errors. |
| `outputs/results_classifiers_runs.csv` | One row per model/seed run, including the selection metric and checkpoint path. |
| `outputs/heatmap_lung_per_image.csv` | One row per model/method/test image: true and predicted class, error group, and heatmap energy inside the lung mask. |
| `outputs/heatmap_lung_summary.csv` | Grouped heatmap summary (all, correct, wrong, Normal <-> Non-COVID) with mean +/- std. |
| `outputs/heatmap_lung_summary.json` | Configuration and main heatmap summary. |
| `outputs/heatmap_lung_summary.png` | Bar chart of lung-mask energy fraction by model and prediction outcome. |
| `outputs/heatmap_examples_<model>.png` | Example heatmaps with the ground-truth lung contour. |

## 7. Data preparation and preprocessing

### Validation of the data

| Check | Result |
|---|---|
| Images and masks pair up by file name in every folder | Passed |
| Image size | All 256x256 |
| Image mode | Grayscale (single channel) |
| Lung masks | Binary (0 and 255), none empty |
| Infection masks | Binary; non-empty **only for COVID-19**, blank for Non-COVID and Normal |
| Identical images across splits | 0 |
| `clean_data.py` over all 39,746 rows | 0 excluded; 4 lung masks flagged `lung_huge` (kept) |

### What the measurements decided

Measured on 300 training images per class:

| Question | Finding | Decision |
|---|---|---|
| Is scaling needed? | Pixels span 0-255 | Scale to 0-1 and normalize |
| Is denoising needed? | Estimated noise is about 1 gray level in 255 | **No denoising** |
| Do classes differ in brightness? | Mean about 138 / 126 / 130 (COVID-19 / Non-COVID / Normal); border about 108 / 93 / 99 | Possible source differences; lung-mask check and brightness jitter address this |
| Is contrast enhancement needed? | Not proven | CLAHE kept as an optional experiment (off by default) |

### Pipeline in `dataset.py` (applied on the fly, nothing is saved to disk)

1. Optional CLAHE on the grayscale image (off by default).
2. Grayscale to 3 channels (pretrained models expect RGB).
3. Resize to 224x224.
4. **Training images only:** rotation up to 10 degrees, zoom 0.9-1.1, brightness and contrast jitter 0.2. Horizontal flip is available but off by default because it moves the heart to the other side.
5. Scale to 0-1 and normalize with ImageNet mean and standard deviation.

The pipeline is applied **inside the training loop**, directly on the Kaggle copy of the data, so there is no separate preprocessed copy of the 33,920 images and the official split is never changed. To verify it on Kaggle before training:

```
%run /kaggle/input/<code-dataset>/preprocess_kaggle.py
```

It prints the split/class counts and the normalized tensor shape and range, and saves `outputs/preprocessing_kaggle.png` with original, CLAHE and augmented examples. The Kaggle dataset is only read, never modified.

## 8. Installation and local setup

```bash
git clone https://github.com/AnaraHayat/LungMask-XAI-CXR.git
cd LungMask-XAI-CXR
```

Create the environment (Windows PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install -r requirements.txt
```

(macOS/Linux: `source venv/bin/activate`.)

**Optional: get the data locally** (only needed to rerun the checks; training runs on Kaggle):

1. Download COVID-QU-Ex from Kaggle and extract it into `data/`.
2. Preview and apply the restructuring (use the name of your extracted folder):
   ```powershell
   python src/restructure_data.py --archive "data/<extracted folder>"
   python src/restructure_data.py --archive "data/<extracted folder>" --apply
   ```
3. Reproduce the checks and lists:
   ```powershell
   python src/check_data_deep.py
   python src/make_manifest.py
   python src/clean_data.py
   ```

`manifest_clean.csv` is already in the repository, so step 3 is optional.

## 9. Training on Kaggle

No local GPU is needed. Training uses a free Kaggle GPU.

1. Create a private Kaggle dataset (for example `covid19`) containing `dataset.py`, `train_classifier.py`, `preprocess_kaggle.py`, `heatmap_lung_check.py` and `manifest_clean.csv` (a `data/` folder is fine too; the scripts search for the files).
2. Open the COVID-QU-Ex dataset page, click **New Notebook**, then **Add Input** and add `covid19`.
3. Notebook settings: Accelerator **GPU T4 x2**, Internet **On** (pretrained weights are downloaded; Kaggle requires phone verification for this).
4. Run the cells:
   ```
   !pip install -q timm grad-cam
   ```
   ```python
   import os
   for dp, dn, fn in os.walk("/kaggle/input"):
       for name in ("train_classifier.py", "preprocess_kaggle.py", "heatmap_lung_check.py"):
           if name in fn:
               print(os.path.join(dp, name))
       if dp.count(os.sep) >= 5:
           dn[:] = []
   ```
   Check the preprocessing on a few images first:
   ```
   %run "PATH_TO_preprocess_kaggle.py"
   ```
   Then train:
   ```
   %run "PATH_TO_train_classifier.py"
   ```
5. Optional: set environment variables in a cell **before** `%run` to choose a subset without editing the file:
   ```python
   import os
   os.environ["MODELS"] = "densenet201,maxvit_tiny_tf_224"  # main models
   os.environ["SEEDS"] = "42,123,2024"                      # 3 seeds
   os.environ["FREEZE_MODES"] = "head,gradual"              # none | head | gradual
   os.environ["SELECT_METRIC"] = "normal_noncovid"          # keep the epoch with fewer Normal <-> Non-COVID errors
   ```
   The default run trains 4 models x 3 seeds in one session and writes the aggregate table automatically.

   The next fine-tuning sweep uses **DenseNet201 and MaxViT-Tiny** as the main models, with `head` and `gradual` modes and `SELECT_METRIC=normal_noncovid`. ResNet50 and MobileNetV2 stay as comparison baselines. To compare against full fine-tuning in the same table, attach the Phase 1 `results_*.json` and `best_*.pt` files in `outputs/` (or run `FREEZE_MODES=none,head,gradual` with the same selection metric). The script prints a `NORMAL <-> NON-COVID FOCUS` table sorted by the combined error count; this is the selection metric, with accuracy and macro F1 as guardrails.
6. For a background run use **Save Version -> Save & Run All (Commit)**. Read the TEST RESULTS block in the Logs tab and download files from the Output tab. The main files are `outputs/results_classifiers.csv` (mean +/- std over seeds) and `outputs/results_classifiers_runs.csv` (one row per seed).
7. To rebuild the summary table without retraining (for example after downloading JSON files from several sessions), set `AGGREGATE_ONLY=1` before `%run`. The script then reads `outputs/results_*.json` and rewrites the two CSV tables.
8. To run the lung-mask heatmap check, attach the checkpoint outputs from step 6 and run:
   ```python
   import os
   os.environ["MODELS"] = "resnet50,densenet201,maxvit_tiny_tf_224,mobilenetv2_100"
   os.environ["SEED"] = "42"
   os.environ["METHODS"] = "gradcam"          # add gradcam++,scorecam for the method comparison
   os.environ["MAX_IMAGES"] = "0"             # 0 = full test split
   os.environ["CHECKPOINT_DIR"] = "/kaggle/working/outputs"
   ```
   ```
   %run "/kaggle/input/<code-dataset>/heatmap_lung_check.py"
   ```
   If the checkpoints live in an attached input dataset, point `CHECKPOINT_DIR` at that folder. Score-CAM is slow; use `MAX_IMAGES=200` for a first Score-CAM pass.

Settings (top of the file or environment variables):

| Run | `MODELS` | `BATCH` | Other |
|---|---|---|---|
| Phase 1 comparison | all four | 64 / 32 / 32 / 128 | `SEEDS=42,123,2024`, `FREEZE_MODE=none` |
| Main fine-tuning sweep | `densenet201,maxvit_tiny_tf_224` | 32 / 32 | `FREEZE_MODES=head,gradual`, `SELECT_METRIC=normal_noncovid`, `SEEDS=42,123,2024` |
| ResNet50 (2016) | `resnet50` | 64 | defaults |
| DenseNet201 (2017) | `densenet201` | 32 | defaults |
| MaxViT-Tiny (2022) | `maxvit_tiny_tf_224` | 32 | defaults |
| MobileNetV2 (2018) | `mobilenetv2_100` | 128 | defaults |
| Limited data | any | 16 / 32 / 64 | `TRAIN_FRACTION` = 0.01 / 0.05 / 0.10, more epochs |
| Frozen backbone | any | 64 | `FREEZE_MODE=head`, `LR=1e-3` |
| Gradual unfreeze | any | 64 | `FREEZE_MODE=gradual`, `FREEZE_EPOCHS=2`, `GRADUAL_EPOCHS=2` |
| Heatmap check | all four | 8 | `SEED=42`, `METHODS=gradcam`, `CHECKPOINT_DIR=...` (add `SELECT_METRIC` if using error-selected checkpoints) |

Protocol: the validation split selects the best epoch; the test split is evaluated once at the end and never used for tuning. Every trained result reported in the README must come from 3 seeds and be shown as mean +/- std. For the fine-tuning ablation, the checkpoint is selected by the combined `Normal -> Non-COVID` + `Non-COVID -> Normal` validation error count (`SELECT_METRIC=normal_noncovid`); accuracy and macro F1 are guardrails, not the target.

## 10. Results

### Classifier comparison on the official test split (6,788 images, 3 seeds)

All runs use the official split (21,715 train / 5,417 validation / 6,788 test images), input 224x224, full fine-tuning, AdamW (learning rate 1e-4, weight decay 0.05), cosine schedule, label smoothing 0.1, mixed precision and early stopping on validation accuracy (patience 3). CLAHE is off (`USE_CLAHE=0`, the default) in this comparison; the on/off ablation is still planned. The validation split selects the best epoch; the test split is evaluated once per run and never used for tuning. Values are mean +/- std over seeds 42, 123 and 2024.

| Model | Year | Params (M) | Accuracy | Macro F1 | Macro AUC | Inference (ms/img) |
|---|---|---|---|---|---|---|
| MaxViT-Tiny | 2022 | 30.41 | **0.9662 +/- 0.0007** | 0.9655 +/- 0.0007 | **0.9955 +/- 0.0009** | 7.26 |
| DenseNet201 | 2017 | 18.10 | 0.9661 +/- 0.0009 | 0.9655 +/- 0.0010 | 0.9946 +/- 0.0012 | 5.37 |
| ResNet50 | 2016 | 23.51 | 0.9516 +/- 0.0019 | 0.9509 +/- 0.0020 | 0.9930 +/- 0.0002 | 3.51 |
| MobileNetV2 | 2018 | 2.23 | 0.9306 +/- 0.0008 | 0.9297 +/- 0.0009 | 0.9881 +/- 0.0004 | 0.95 |

MaxViT-Tiny and DenseNet201 are statistically tied: the accuracy difference is under 0.005 percentage points, far below the seed-to-seed variation. MobileNetV2 is about 13.6x smaller and 7.6x faster than MaxViT-Tiny, at about 3.6 accuracy points lower. ResNet50 sits between them.

**Choice for later phases.** A reasonable default for the explanation phases is DenseNet201: it matches MaxViT-Tiny within noise, has about 40% fewer parameters (18.10M vs 30.41M) and is about 26% faster per image (5.37 vs 7.26 ms). MaxViT-Tiny remains the accuracy leader by a negligible margin and can be used as a second check.

### Per-class metrics (mean +/- std over 3 seeds)

| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| MaxViT-Tiny | COVID-19 | 0.9921 +/- 0.0058 | 0.9809 +/- 0.0046 | 0.9865 +/- 0.0012 |
| MaxViT-Tiny | Non-COVID | 0.9560 +/- 0.0063 | 0.9620 +/- 0.0107 | 0.9589 +/- 0.0022 |
| MaxViT-Tiny | Normal | 0.9485 +/- 0.0059 | 0.9540 +/- 0.0068 | 0.9512 +/- 0.0016 |
| DenseNet201 | COVID-19 | 0.9927 +/- 0.0019 | 0.9815 +/- 0.0036 | 0.9871 +/- 0.0008 |
| DenseNet201 | Non-COVID | 0.9559 +/- 0.0043 | 0.9606 +/- 0.0065 | 0.9582 +/- 0.0011 |
| DenseNet201 | Normal | 0.9478 +/- 0.0065 | 0.9547 +/- 0.0026 | 0.9512 +/- 0.0024 |
| ResNet50 | COVID-19 | 0.9703 +/- 0.0035 | 0.9768 +/- 0.0032 | 0.9735 +/- 0.0002 |
| ResNet50 | Non-COVID | 0.9577 +/- 0.0019 | 0.9256 +/- 0.0059 | 0.9414 +/- 0.0028 |
| ResNet50 | Normal | 0.9250 +/- 0.0047 | 0.9508 +/- 0.0014 | 0.9377 +/- 0.0029 |
| MobileNetV2 | COVID-19 | 0.9616 +/- 0.0024 | 0.9571 +/- 0.0059 | 0.9593 +/- 0.0017 |
| MobileNetV2 | Non-COVID | 0.9394 +/- 0.0059 | 0.8955 +/- 0.0031 | 0.9169 +/- 0.0034 |
| MobileNetV2 | Normal | 0.8896 +/- 0.0072 | 0.9377 +/- 0.0058 | 0.9130 +/- 0.0020 |

### Normal vs Non-COVID confusion (mean +/- std over 3 seeds)

| Model | Normal -> Non-COVID | Non-COVID -> Normal | Total |
|---|---|---|---|
| MaxViT-Tiny | 91.0 +/- 14.0 | 74.3 +/- 13.3 | 165.3 |
| DenseNet201 | 89.0 +/- 5.3 | 79.3 +/- 13.3 | 168.3 |
| ResNet50 | 74.3 +/- 8.0 | 127.0 +/- 4.4 | 201.3 |
| MobileNetV2 | 102.3 +/- 12.7 | 174.7 +/- 9.7 | 277.0 |

The Normal <-> Non-COVID pair is the dominant error for every model. MobileNetV2 makes the most Non-COVID -> Normal mistakes (174.7 on average), while ResNet50 makes noticeably more Non-COVID -> Normal errors than Normal -> Non-COVID errors.

F1 and recall are taken from `outputs/results_classifiers.csv`; precision is computed from the per-run test blocks printed in the log. All values are rounded to 4 decimal places. `outputs/results_classifiers_runs.csv` has one row per seed, and each `results_<TAG>.json` stores the full per-run metrics (including precision).

### Earlier ConvNeXt-Tiny baseline (single seed, not part of the comparison)

An earlier ConvNeXt-Tiny run (seed 42) reached 96.61% accuracy, 0.9656 macro F1 and 0.9956 macro AUC. It was not rerun with 3 seeds, so it is not part of the table above. Its confusion matrix was:

```
[[2341   20   34]
 [   4 2164   85]
 [   9   78 2053]]
```

### Next measurements (scripts ready, Kaggle runs pending)

**Fine-tuning for Normal <-> Non-COVID errors.** The next sweep uses DenseNet201 and MaxViT-Tiny as the main models with `FREEZE_MODES=head,gradual`, `SELECT_METRIC=normal_noncovid` and 3 seeds each; ResNet50 and MobileNetV2 remain comparison baselines. The primary metric is the combined `Normal -> Non-COVID` + `Non-COVID -> Normal` error count, not accuracy. No results are reported until the runs finish.

**Lung-mask heatmap check.** `heatmap_lung_check.py` runs Grad-CAM, Grad-CAM++ and Score-CAM on the test split for all four checkpoints and reports the fraction of heatmap energy inside the ground-truth lung mask, split by correct vs wrong predictions and by the two Normal <-> Non-COVID error directions. Two models with very similar accuracy can still differ in whether their heatmaps actually fall on the lungs; this check is designed to measure that. No results are reported yet.

**Model weights** are too large for git (over 100 MB). They are shared through a GitHub Release or a Drive link; ask the repository owner.

## 11. Project status and roadmap

- [x] Dataset study, restructuring and cleaning
- [x] Preprocessing and augmentation (`dataset.py`)
- [x] Phase 1 training script: 4 models, 3 seeds, per-class metrics, parameters, inference time, results CSV
- [x] Earlier baseline: ConvNeXt-Tiny, seed 42 (96.61%, preliminary single-seed result)
- [x] Phase 1 runs: ResNet50, DenseNet201, MaxViT-Tiny, MobileNetV2 (3 seeds each; best mean 96.62%)
- [ ] Fine-tuning ablation: `head` and `gradual` on DenseNet201 and MaxViT-Tiny, judged by Normal <-> Non-COVID errors (next)
- [ ] Limited-data runs (accuracy vs. training-set size)
- [ ] Ablations: CLAHE on/off; lung-masked images (background removed)
- [ ] Lung segmentation model (`lung_seg`)
- [ ] Infection segmentation model (`infection_seg`, COVID-19 masks only)
- [ ] Explanation methods: Grad-CAM, Grad-CAM++, Score-CAM (script ready; Kaggle run pending)
- [ ] Lung-overlap metric and infection-overlap metric (lung-mask part implemented; Kaggle run pending)
- [ ] Web app in `app/`
- [ ] Final report

## 12. Limitations

- The dataset has **no patient IDs**, so images of the same patient may appear in both train and test. This cannot be checked and may make accuracy look slightly higher.
- Infection masks exist only for COVID-19, so infection-overlap evaluation covers COVID-19 only.
- Non-COVID is a mixed class (viral and bacterial pneumonia).
- The data pools several sources; brightness differences between classes suggest possible source shortcuts.
- The lung-mask heatmap check measures where explanation energy falls. A high inside-lung fraction does not prove that the model uses clinically relevant evidence, only that its heatmap is not mostly outside the lungs.
- The heatmap check uses the ground-truth lung masks for measurement; it is not an evaluation of the segmentation model.
- **Results come from one dataset (COVID-QU-Ex) unless the external ChestX-ray14 check is completed.** The official test split is from the same distribution, so it is not an external validation.
- Any result from a single run is preliminary. The Phase 1 comparison is reported as the mean +/- std over 3 seeds; the earlier ConvNeXt-Tiny baseline is still a single-seed result.
- **This is a research and coursework project, not a medical device.** It must not be used for diagnosis or treatment decisions.

## 13. Related work

- **COVID-QU-Ex dataset** - Qatar University and University of Dhaka: https://www.kaggle.com/datasets/anasmohammedtahir/covidqu
- **LungMaxViT** - Fu et al., Scientific Reports, 2025: https://www.nature.com/articles/s41598-025-90607-x (CNN with Squeeze-and-Excitation in front of MaxViT; CLAHE, Gaussian denoising, flipping, Grad-CAM; about 96.8% accuracy on COVID-QU-Ex)
- **Explainable knowledge distillation** - Mir and Rizvi: link to be added (student OFA-595 distilled from VGG19, DenseNet-201, Visformer-S and AutoFormer; Score-CAM; up to about 97% accuracy)
- **ExplainCXR** - arXiv 2508.15251: https://arxiv.org/abs/2508.15251 (lung-mask-verified explainable detection; to be reviewed against this project's contribution)

## 14. Contributing

```bash
git pull                              # before you start
git checkout -b my-feature            # work on a branch
git add .
git commit -m "describe the change"
git push -u origin my-feature         # then open a Pull Request
```

Please do not commit data, `venv/` or model weights. Report new results by adding a row to the table in section 10.

## 15. Acknowledgements

Dataset by the COVID-QU-Ex authors (Qatar University and University of Dhaka). Models are loaded through the `timm` library with ImageNet-pretrained weights.

## 16. Future work

Planned within this project:

1. **External validation on a second source.** Normal vs. Pneumonia on ChestX-ray14 (it has no COVID class, so this is a generalization check only), and a second COVID source if one is found and checked for overlap with COVID-QU-Ex.
2. **More explanation methods** compared with the same lung-mask metrics (Grad-CAM, Grad-CAM++, Score-CAM, and others if time allows).
3. **Lung-aware training** (masked or cropped input, heatmap-outside-lung penalty) compared against the baseline.
4. **Efficiency.** Report parameters and inference time for every model, and try a small student model via knowledge distillation (as in Mir & Rizvi 2025) if time allows.
5. **Web app.** Upload an X-ray and get prediction, lung mask, infection mask, heatmap and a reliability warning.

Outside this project (ideas for later only):

- Medical foundation models and multimodal self-supervised models (future work in Fu et al. 2025).
- Hospital pilot studies, regulatory alignment (e.g. FDA) and PACS integration (future work in Mir & Rizvi 2025).
- Edge deployment with very low latency.