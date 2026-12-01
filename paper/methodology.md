# Methods

## 1. Study design and objectives

This study was a retrospective, single-dataset, model-development and internal-validation study of three-class chest radiograph classification. The primary objective was to distinguish **Normal**, **Bacterial pneumonia**, and **Viral pneumonia** on frontal chest radiographs using transfer learning. The secondary objective was to define a reproducible protocol for evaluating whether classifier explanations are spatially consistent with the lungs. No prospective recruitment, clinical intervention, or patient-level data collection was performed. The study was designed with reference to the TRIPOD+AI reporting framework for prediction-model studies.

The unit of analysis was the chest radiograph. Patient-level grouping was used only to construct leakage-safe data splits; it was not used as a covariate in the statistical analysis.

## 2. Dataset

### 2.1 Data source

The study used the publicly available **Chest X-Ray Pneumonia Dataset** distributed through Kaggle (`divyam6969/chest-xray-pneumonia-dataset`). The release contains frontal chest radiographs labelled as **NORMAL**, **BACTERIAL**, or **VIRAL**. Images were grayscale and varied in native resolution. The dataset did not provide lung masks, infection masks, or structured clinical metadata.

The release contained **5,256 labelled images**. The class distribution of the full release was 2,550 bacterial, 1,351 normal, and 1,355 viral images.

### 2.2 Label definition

The three classes were encoded as:

```text
0 = Normal
1 = Bacterial
2 = Viral
```

Labels were used as provided in the dataset; no independent radiological re-annotation or adjudication was performed. A binary **Normal vs. Pneumonia** view was derived at evaluation time by merging the bacterial and viral classes. This binary view was used only for error analysis and was not used as a training target.

### 2.3 Inclusion and exclusion

The split-generation procedure read every image to compute an MD5 hash. No unreadable image was encountered in the split pool. Of the 40 images in the original test folder, **30** shared a filename-derived patient group or an MD5 hash with the training pool and were excluded to prevent leakage. The remaining **10 normal images** were retained as an unused extra set. They were not used for training, model selection, or primary evaluation.

After these exclusions, **5,216 images** were available for the main analysis.

## 3. Data partitioning and leakage control

The 5,216 images were partitioned into training, validation, and test sets using a group-aware stratified procedure. Explicit patient identifiers were not supplied with the release, so filename-derived patient keys were used as a proxy. Images sharing the same proxy patient key, and images with identical MD5 hashes, were kept in the same split.

A 20-fold grouped stratified partition was generated with `StratifiedGroupKFold`. Fourteen folds were assigned to training, three to validation, and three to test, corresponding to an approximate **70% / 15% / 15%** split. The split was generated once with a fixed random seed and held constant across all models and training seeds.

The final class distribution is shown in Table 1.

**Table 1. Class distribution by split.**

| Split | Normal | Bacterial | Viral | Total |
|---|---:|---:|---:|---:|
| Training | 948 | 1,706 | 938 | 3,592 |
| Validation | 208 | 369 | 202 | 779 |
| Test | 185 | 455 | 205 | 845 |
| **Total used** | **1,341** | **2,530** | **1,345** | **5,216** |

The 5,216 images formed **2,635 groups**. No group appeared in more than one split. The training set was imbalanced (47.5% bacterial, 26.4% normal, 26.1% viral), and the test set was also bacterial-heavy (53.8% bacterial, 21.9% normal, 24.3% viral); the majority-class test accuracy was 53.85%.

A data-quality issue was identified during grouping: **808 groups contained both bacterial and viral images**. These groups were kept intact in a single split to avoid leakage. This pattern may reflect genuine mixed infections, inconsistent image-level labels, or limitations of the filename-derived patient proxy. It was treated as a label-ambiguity issue and is acknowledged as a methodological limitation.

The 845-image test set was an **internal held-out set** derived from the original training pool. It was not an external validation set. The test set was not used for hyperparameter tuning, early stopping, or checkpoint selection. Each model was evaluated on the test set once, after the best validation checkpoint had been selected.

## 4. Preprocessing and augmentation

All images were processed on the fly during training and evaluation; no preprocessed copy of the dataset was written to disk. The preprocessing pipeline was:

1. Read the image in grayscale.
2. Optionally apply contrast-limited adaptive histogram equalization (CLAHE). CLAHE was disabled in the primary protocol and reserved for an ablation.
3. Convert the grayscale image to three channels to match ImageNet-pretrained weights.
4. Resize to 224 × 224 pixels using bilinear interpolation for the primary protocol. A 320 × 320 input was used only in the secondary exploratory protocol for selected models.
5. Convert to a tensor and normalize using the ImageNet mean and standard deviation:
   - mean = `[0.485, 0.456, 0.406]`
   - standard deviation = `[0.229, 0.224, 0.225]`

Training images received light augmentation:

- random affine transformation with rotation up to ±10° and scale between 0.9 and 1.1;
- random brightness and contrast jitter with factor 0.2;
- horizontal flip was **disabled** in the primary protocol because it reverses cardiac situs and other left–right anatomical cues. It was enabled only in the secondary exploratory protocol to match prior work.

No denoising was applied because pilot measurements indicated that image noise was negligible relative to the 8-bit intensity range. Validation and test images received only resizing, three-channel conversion, tensor conversion, and ImageNet normalization.

## 5. Model development

### 5.1 Transfer learning strategy

All classifiers were initialized with ImageNet-pretrained weights from the `timm` library. The original classification layer was replaced with a three-unit linear classifier corresponding to the three target classes. The models were trained with full fine-tuning in the primary comparison. Frozen-backbone and gradual-unfreezing modes were evaluated as secondary ablations.

The primary model set was chosen to represent modern convolutional, transformer, hybrid, and lightweight architectures:

**Table 2. Primary model set (final three-seed comparison).**

| Model | Family | Parameters (M) | Input |
|---|---|---:|---:|
| MaxViT-Tiny | Hybrid CNN–transformer | 30.41 | 224 × 224 |
| ConvNeXtV2-Tiny | CNN | 27.87 | 224 × 224 |
| DeiT III-Small | Transformer | 21.68 | 224 × 224 |
| MobileNetV4-Conv-Small | Lightweight CNN | 2.50 | 224 × 224 |

Three earlier backbones were retained as reference models for continuity with preliminary experiments:

**Table 3. Reference model set.**

| Model | Family | Parameters (M) | Input |
|---|---|---:|---:|
| ResNet-50 | CNN | 23.51 | 224 × 224 |
| DenseNet-201 | CNN | 18.10 | 224 × 224 |
| MobileNetV2 | Lightweight CNN | 2.23 | 224 × 224 |

The reference models were not pooled with the primary three-seed comparison. They were retained as optional points of comparison for continuity with earlier experiments.

### 5.2 Fine-tuning modes

Three fine-tuning strategies were supported:

- **Full fine-tuning:** all model parameters were updated.
- **Frozen backbone:** only the classification head was trained.
- **Gradual unfreezing:** the head was trained first, then the last backbone stage or stages were unfrozen, and finally the whole network was fine-tuned at a reduced learning rate.

The primary comparison used full fine-tuning. The other modes were used only in secondary ablation experiments.

## 6. Training protocol

### 6.1 Primary protocol

The primary training configuration is summarised in Table 4.

**Table 4. Primary and secondary training protocols.**

| Component | Primary protocol | Secondary exploratory protocol |
|---|---|---|
| Input size | 224 × 224 | 320 × 320 (ConvNeXtV2-Tiny, DeiT III-Small) |
| Optimizer | AdamW | SGD |
| Learning rate | 1 × 10⁻⁴ | 1 × 10⁻³ |
| Weight decay | 0.05 | 1 × 10⁻⁴ |
| Momentum | — | 0.9 |
| Scheduler | Cosine annealing | Cosine annealing |
| Loss | Cross-entropy with label smoothing 0.1 | Class-weighted cross-entropy with label smoothing 0.1 |
| Batch size | 32 (MaxViT-Tiny), 64 (ConvNeXtV2-Tiny), 64 (DeiT III-Small), 128 (MobileNetV4-Conv-Small) | 64 (ConvNeXtV2-Tiny), 64 (DeiT III-Small) |
| Maximum epochs | 10 | 50 |
| Early-stopping patience | 3 | 10 |
| Checkpoint selection | Validation macro-F1 | Validation macro-F1 |
| Mixed precision | FP16 | FP16 |
| Test-time augmentation | None | Optional horizontal-flip averaging |

The primary protocol used unweighted cross-entropy. Because the classes were imbalanced, macro-averaged F1, per-class recall, and the confusion matrix were emphasised over overall accuracy. A class-weighted variant was evaluated only in the secondary exploratory protocol.

The best checkpoint for each run was selected on validation macro-F1. Validation accuracy was also monitored but was not used to choose between checkpoints. Early stopping was triggered when the validation selection metric failed to improve for the specified patience. The test split was evaluated once per run after checkpoint selection.

### 6.2 Secondary exploratory protocol

The secondary protocol used SGD with momentum, class-weighted cross-entropy, CutMix, stochastic depth (drop-path rate 0.1), and a 320 × 320 input for ConvNeXtV2-Tiny and DeiT III-Small. Horizontal flip was enabled. Checkpoints were selected on validation macro-F1. These runs were single-seed exploratory experiments and were not used for the primary three-seed comparison.

## 7. Evaluation

### 7.1 Classification metrics

The following metrics were computed on the held-out test set:

- **Accuracy:** overall proportion of correctly classified images.
- **Macro F1:** unweighted mean of the per-class F1 scores.
- **Macro AUC:** macro-averaged one-vs-rest area under the receiver operating characteristic curve.
- **Per-class precision, recall, and F1:** reported for Normal, Bacterial, and Viral classes.
- **Confusion matrix:** 3 × 3 matrix of true versus predicted classes.
- **Normal ↔ Pneumonia error counts:** the number of Normal images predicted as bacterial/viral and the number of bacterial/viral images predicted as Normal.
- **Binary Normal vs. Pneumonia accuracy, sensitivity, and specificity:** derived by merging the bacterial and viral classes.

The primary reported metrics were macro F1 and macro AUC, with accuracy reported for comparability. Per-class recall was reported because class-specific sensitivity is clinically more informative than overall accuracy in an imbalanced dataset.

### 7.2 Error analysis

Errors were analysed using the confusion matrix and the two Normal ↔ Pneumonia error directions. The bacterial–viral confusion rate was examined separately because it was expected to be the dominant error mode. Error counts were reported alongside aggregate metrics to avoid hiding clinically important mistakes behind a single accuracy value.

### 7.3 Efficiency

For each model, the total number of parameters and the mean forward-pass inference time per image were recorded. Inference time was measured after warm-up on the same device used for evaluation. These measurements were used to compare predictive performance with model size and computational cost.

## 8. Statistical analysis

Each primary model was trained with three random seeds: **42, 123, and 2024**. Results were summarised as the mean and standard deviation across seeds. The three seeds were treated as repeated runs of the same experimental condition, not as independent samples from a population.

No a priori sample-size or power calculation was performed; the study used the full public release. No formal hypothesis testing was performed because three seeds provide limited power for stable inferential testing. Comparisons between models were interpreted descriptively using the mean, standard deviation, and per-class error patterns. Confidence intervals and formal equivalence tests were not computed.

The test set was shared across models, so comparisons were paired at the level of the fixed data split. No test-set information was used to select models or hyperparameters.

## 9. Explainability analysis

A reproducible explainability protocol was specified as a secondary aim. For each test image, class activation maps were to be generated for the predicted class using:

- Grad-CAM;
- Grad-CAM++;
- Score-CAM.

The target layer was the last spatial feature map of each architecture:

| Architecture | Target layer |
|---|---|
| ResNet | `layer4[-1]` |
| DenseNet | `features.norm5` |
| MaxViT | `norm` |
| MobileNet | `conv_head` |

The primary explainability metric was the **fraction of non-negative heatmap energy falling inside a lung mask**. For a heatmap \(H\) and a binary lung mask \(M\), the inside-lung energy fraction was defined as

\[
E_{\text{in}} = \frac{\sum_{i,j} \max(H_{ij}, 0)\,M_{ij}}{\sum_{i,j} \max(H_{ij}, 0)},
\]

where the mask was resized to the heatmap resolution and \(M_{ij} \in \{0,1\}\). The metric was computed per image and then averaged across images. It was to be reported separately for correct and incorrect predictions and for the two Normal ↔ Pneumonia error directions. A high inside-lung fraction would indicate that the explanation energy is spatially concentrated in the lungs; it would not by itself prove that the model uses clinically meaningful evidence.

Because the Chest X-Ray Pneumonia dataset does not provide lung masks, mask-based explainability could not be evaluated with ground-truth masks. We therefore performed an exploratory pseudo-mask analysis on a small external sample from BDCXR-3257 (nine images: three Normal, three Bacterial, and three Viral). A pseudo-lung mask was generated for each image with CLAHE, Otsu thresholding, and largest-contour selection. Grad-CAM was computed for the predicted class, and \(E_{\text{in}}\) was calculated as defined above. This analysis is descriptive only: the pseudo-masks are not expert annotations, the sample is small, and the results are not used to make claims about localisation accuracy or clinical validity. No XAI performance claims are made for the primary internal dataset.

## 10. Reproducibility and implementation

The pipeline was implemented in Python using PyTorch, `timm`, scikit-learn, OpenCV, NumPy, pandas, and Matplotlib. Training used mixed-precision FP16 on an NVIDIA T4 GPU. Local CPU runs were used only for pipeline verification and preliminary smoke tests.

The following steps were fixed across runs:

- the same group-safe split file;
- the same preprocessing and augmentation pipeline;
- the same model initialization source (ImageNet pretrained weights);
- the same random seeds for the primary comparison;
- the same checkpoint-selection rule within each protocol;
- a single test-set evaluation per run.

The manifest, split file, and code were version-controlled. Raw images, preprocessed copies, and model weights were not committed to the repository because of size and licensing constraints. Model checkpoints were stored separately and referenced by run-specific metadata.

## 11. Ethical considerations

The study used a publicly available, de-identified chest radiograph dataset. No identifiable patient information was accessed, and no prospective patient contact occurred. Data use followed the terms and license of the Kaggle dataset. The study was a methodological and proof-of-concept investigation; it was not a clinical trial and did not produce a diagnostic device. The models and explanations are not intended for clinical decision-making.

## 12. Data and code availability

The chest radiograph dataset is publicly available through Kaggle. The project repository contains the manifest, the fixed split file, and the training and evaluation code. Raw images, preprocessed copies, and trained model weights are not redistributed because of size and licensing constraints; model checkpoints are stored separately and can be made available on reasonable request.

## 13. Methodological limitations

The main methodological limitations were:

1. **Single dataset and internal test set.** All reported test results come from a held-out split of the same data source. No external validation was performed, so generalization to other hospitals, scanners, or populations is unknown.
2. **Image-level labels.** The unit of analysis was the image, and labels were used as provided. No independent radiological adjudication was performed.
3. **Approximate patient grouping.** Explicit patient identifiers were unavailable. Filename-derived proxy keys were used for grouping, and 808 groups contained both bacterial and viral labels. This may reflect genuine mixed infections or label/identifier inconsistency.
4. **Class imbalance.** Bacterial images were over-represented, especially in the test set. Macro-F1 and per-class recall were used to reduce accuracy-dominated conclusions, but the imbalance still limits precision for minority classes.
5. **No ground-truth lung masks.** Mask-based explanation validation could not be performed with expert annotations. An exploratory pseudo-mask analysis was performed on a small external sample, but pseudo-masks are not ground truth and the sample is too small for firm conclusions.
6. **No calibration or clinical-utility analysis.** Calibration curves, decision-curve analysis, and prospective clinical evaluation were not performed.
7. **Limited seed-based inference.** Three seeds provide a descriptive measure of run-to-run variability but are insufficient for strong inferential claims.
8. **Population scope.** The source collection is not a general adult screening population, so the findings should not be generalised to adult chest radiography without further validation.

## References to insert

The final manuscript should cite the dataset release and the model/method papers, including:

- the Kaggle Chest X-Ray Pneumonia Dataset release;
- the BDCXR-3257 dataset used for the exploratory pseudo-mask sample;
- ResNet, DenseNet, MobileNetV2, MaxViT, ConvNeXtV2, DeiT III, and MobileNetV4;
- Grad-CAM, Grad-CAM++, and Score-CAM;
- the TRIPOD+AI reporting guideline for prediction-model studies.
