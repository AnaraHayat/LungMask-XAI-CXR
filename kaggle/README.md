# Kaggle: full 3-seed training

Notebook: [`full_3seed_training.ipynb`](full_3seed_training.ipynb)

## 1. Upload two Kaggle datasets

### A. Raw images

Upload the Chest X-Ray Pneumonia images with this layout:

```text
chest_xray_pneumonia/
├── train/
│   ├── NORMAL/
│   ├── BACTERIAL/
│   └── VIRAL/
└── test/
    ├── NORMAL/
    ├── BACTERIAL/
    └── VIRAL/
```

### B. Code bundle

Upload a small dataset with this structure:

```text
code_bundle/
├── train_classifier.py
├── verify_manifest.py
├── preprocess_kaggle.py
├── src/
│   └── dataset.py
└── data/
    └── manifest_pneumonia_split.csv
```

Do **not** upload raw images or model checkpoints in the code bundle.

## 2. Notebook settings

- Accelerator: **GPU T4 x2**
- Internet: **On**

## 3. Run

Open `full_3seed_training.ipynb` and run the cells from top to bottom.

The notebook:

1. Installs `timm`.
2. Finds the code bundle, manifest and raw dataset automatically.
3. Checks that the manifest has **3,592 / 779 / 845** rows.
4. Runs `verify_manifest.py` and `preprocess_kaggle.py`.
5. Trains four models for seeds **42, 123, 2024**:
   - `maxvit_tiny_tf_224`, batch 32
   - `convnextv2_tiny`, batch 64
   - `deit3_small_patch16_224`, batch 64
   - `mobilenetv4_conv_small`, batch 128
6. Rebuilds the mean ± std summary.
7. Zips the results without the large `.pt` checkpoints.

## 4. Outputs

Under `/kaggle/working/outputs/transfer_pneumonia/`:

- `results_classifiers.csv` — mean ± std across seeds
- `results_classifiers_runs.csv` — one row per model/seed
- `results_<TAG>.json` — per-run metrics
- `history_<TAG>.csv`, `curves_<TAG>.png`
- `best_<TAG>.pt` — best validation checkpoint

Download `transfer_pneumonia_3seed_results.zip` before the session ends.

## 5. Exploratory pseudo-mask XAI

The notebook also contains a section for exploratory pseudo-mask XAI:

- It expects the BDCXR-3257 dataset under `/kaggle/input`.
- It samples three images per class from the test split.
- It generates Grad-CAM heatmaps for the predicted class.
- It creates pseudo-lung masks with CLAHE, Otsu thresholding and largest-contour selection.
- It computes the inside-lung energy fraction `E_in`.
- It writes results to `/kaggle/working/outputs/pseudo_mask_xai/`.

The pseudo-masks are not expert annotations. Treat the XAI results as exploratory.

## 6. Troubleshooting

If you see `ModuleNotFoundError: No module named 'src'`, the code bundle was uploaded with `dataset.py` at its root instead of inside `src/`. The notebook now makes a writable copy in `/kaggle/working/code_bundle` and creates `src/dataset.py` automatically. You can also fix the upload by using this structure:

```text
code_bundle/
├── train_classifier.py
├── verify_manifest.py
├── preprocess_kaggle.py
├── src/
│   └── dataset.py
└── data/
    └── manifest_pneumonia_split.csv
```

## 7. If the session times out

The full run may not fit in one Kaggle session. To split it:

- Edit `RUNS` in the training cell to include only the remaining models.
- Download the output folder before the session ends.
- Upload the downloaded output as a Kaggle dataset, copy it into `/kaggle/working/outputs/transfer_pneumonia`, and run the aggregate-only cell.

The training script uses one GPU even when T4 x2 is selected.
