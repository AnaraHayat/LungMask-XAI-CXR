# Results

## 1. Internal validation of the primary models

The primary comparison used the fixed 845-image internal held-out test set. Each of the four models was trained with three random seeds (42, 123, and 2024), giving 12 runs in total. The test set was evaluated once per run after checkpoint selection on validation macro-F1. Results are reported as mean ± standard deviation across seeds.

**Table 1. Primary three-seed results on the internal test set (n = 845).**

| Model | Parameters (M) | Accuracy | Macro-F1 | Macro-AUC | Inference (ms/image) | Epochs |
|---|---:|---:|---:|---:|---:|---:|
| **ConvNeXtV2-Tiny** | 27.87 | **0.8339 ± 0.0060** | **0.8309 ± 0.0093** | **0.9320 ± 0.0043** | 5.72 ± 0.02 | 6–10 |
| MaxViT-Tiny | 30.41 | 0.8276 ± 0.0072 | 0.8305 ± 0.0015 | 0.9263 ± 0.0046 | 7.96 ± 0.14 | 10 |
| DeiT III-Small | 21.68 | 0.8174 ± 0.0138 | 0.8214 ± 0.0054 | 0.9281 ± 0.0012 | 3.78 ± 0.00 | 5–10 |
| MobileNetV4-Conv-Small | 2.50 | 0.7890 ± 0.0042 | 0.7752 ± 0.0100 | 0.8971 ± 0.0021 | 0.43 ± 0.01 | 9–10 |

ConvNeXtV2-Tiny achieved the highest mean accuracy and macro-F1, but the difference from MaxViT-Tiny was small (macro-F1 difference = 0.0004) and much smaller than the between-seed variability. The two models should therefore be regarded as effectively tied on predictive performance. MaxViT-Tiny was more stable across seeds, whereas ConvNeXtV2-Tiny had the higher mean.

DeiT III-Small was intermediate: its macro-AUC was close to ConvNeXtV2-Tiny, but its accuracy and macro-F1 were lower. MobileNetV4-Conv-Small was the fastest model by a large margin (0.43 ms/image) and had only 2.50 M parameters, but its macro-F1 was approximately five points lower than the leading models.

Figure 1 shows the primary comparison, and Figure 2 shows the per-class F1 scores.

- `outputs/transfer_pneumonia/analysis/fig_primary_comparison.png`
- `outputs/transfer_pneumonia/analysis/fig_per_class_f1.png`

## 2. Per-class performance and error analysis

Table 2 reports per-class metrics for ConvNeXtV2-Tiny, the best model by mean macro-F1.

**Table 2. Per-class performance of ConvNeXtV2-Tiny (mean ± SD across three seeds).**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9467 ± 0.0194 | 0.9856 ± 0.0062 | 0.9656 ± 0.0091 | 185 |
| Bacterial | 0.8560 ± 0.0134 | 0.8432 ± 0.0125 | 0.8494 ± 0.0037 | 455 |
| Viral | 0.6798 ± 0.0018 | 0.6764 ± 0.0489 | 0.6775 ± 0.0239 | 205 |

Normal images were classified most reliably. Bacterial performance was moderate. Viral performance was the main weakness: viral recall was 0.676, meaning that approximately one third of viral images were missed. The mean confusion matrix (Figure 3) shows that the dominant error was Bacterial ↔ Viral confusion, not Normal ↔ Pneumonia confusion.

**Table 3. Mean confusion matrix for ConvNeXtV2-Tiny across seeds.**

| True class | Predicted Normal | Predicted Bacterial | Predicted Viral |
|---|---:|---:|---:|
| Normal | 182.3 (98.6%) | 2.0 (1.1%) | 0.7 (0.4%) |
| Bacterial | 6.7 (1.5%) | 383.7 (84.3%) | 64.7 (14.2%) |
| Viral | 3.7 (1.8%) | 62.7 (30.6%) | 138.7 (67.6%) |

Values are mean counts across seeds; percentages are row-normalised. The matrix is visualised in:

- `outputs/transfer_pneumonia/analysis/fig_confusion_convnextv2_tiny.png`

Table 4 summarises the two directional confusion rates. For ConvNeXtV2-Tiny, 14.2% of bacterial images were predicted as viral, and 30.6% of viral images were predicted as bacterial. Normal ↔ Pneumonia confusion was much less frequent.

**Table 4. Directional error rates (mean ± SD across seeds, %).**

| Model | Bacterial → Viral | Viral → Bacterial | Normal → Pneumonia (n) | Pneumonia → Normal (n) |
|---|---:|---:|---:|---:|
| ConvNeXtV2-Tiny | 14.2 ± 1.0 | 30.6 ± 4.3 | 2.7 ± 1.2 | 10.3 ± 3.4 |
| MaxViT-Tiny | 18.3 ± 3.3 | 25.2 ± 2.9 | 1.0 ± 0.8 | 9.7 ± 3.1 |
| DeiT III-Small | 19.6 ± 5.9 | 26.2 ± 7.0 | 4.3 ± 2.9 | 7.0 ± 1.3 |
| MobileNetV4-Conv-Small | 14.1 ± 2.0 | 38.5 ± 3.4 | 6.3 ± 1.2 | 29.0 ± 6.9 |

When Bacterial and Viral were merged into a single Pneumonia class, all four models performed well above their three-class performance. ConvNeXtV2-Tiny achieved a binary Normal vs Pneumonia accuracy of 0.9846 ± 0.0043, sensitivity 0.9843 ± 0.0061, and specificity 0.9856 ± 0.0062. This confirms that the main difficulty is not detecting pneumonia but separating its bacterial and viral aetiologies.

**Table 5. Derived binary Normal vs Pneumonia performance (mean ± SD across seeds).**

| Model | Binary accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|
| ConvNeXtV2-Tiny | 0.9846 ± 0.0043 | 0.9843 ± 0.0061 | 0.9856 ± 0.0062 |
| MaxViT-Tiny | 0.9874 ± 0.0045 | 0.9854 ± 0.0057 | 0.9946 ± 0.0000 |
| DeiT III-Small | 0.9866 ± 0.0053 | 0.9894 ± 0.0015 | 0.9766 ± 0.0190 |
| MobileNetV4-Conv-Small | 0.9582 ± 0.0055 | 0.9561 ± 0.0079 | 0.9658 ± 0.0031 |

## 3. Training behaviour and efficiency

Figure 4 shows validation macro-F1 during training for all models and seeds. Several runs stopped before the 10-epoch maximum because the validation selection metric did not improve for three consecutive epochs. This was expected under the pre-specified early-stopping rule and is reported in Table 1.

- `outputs/transfer_pneumonia/analysis/fig_training_curves.png`

Figure 5 shows the trade-off between inference time and macro-F1. MobileNetV4-Conv-Small is the clear efficiency choice, while ConvNeXtV2-Tiny and MaxViT-Tiny provide the best predictive performance at higher computational cost.

- `outputs/transfer_pneumonia/analysis/fig_efficiency_tradeoff.png`

## 4. Exploratory pseudo-mask explainability

Because the dataset provides no ground-truth lung masks, mask-based explainability was evaluated only as an exploratory analysis. A small external sample from the BDCXR-3257 dataset was used: three images per class (nine images in total). Grad-CAM heatmaps were generated for the predicted class, and a pseudo-lung mask was produced with CLAHE, Otsu thresholding, and largest-contour selection. The inside-lung energy fraction was computed as

\[
E_{\text{in}} = \frac{\sum_{i,j}\max(H_{ij},0)\,M_{ij}}{\sum_{i,j}\max(H_{ij},0)},
\]

where \(H\) is the Grad-CAM heatmap and \(M\) is the pseudo-mask. The pseudo-masks are not expert annotations, so the results are descriptive and cannot be interpreted as ground-truth localisation accuracy.

**Table 6. Exploratory inside-lung energy fraction on the nine-image external sample.**

| Group | Mean \(E_{\text{in}}\) | SD | n |
|---|---:|---:|---:|
| Predicted Normal | 0.7773 | 0.1517 | 5 |
| Predicted Bacterial | 0.6526 | 0.1430 | 2 |
| Predicted Viral | 0.5537 | 0.0759 | 2 |
| Correct prediction | 0.6793 | 0.1785 | 6 |
| Incorrect prediction | 0.7412 | 0.1195 | 3 |

Six of the nine sampled images were classified correctly. The mean \(E_{\text{in}}\) was highest for predicted Normal images and lowest for predicted Viral images, but the group sizes are very small and the confidence intervals overlap. The incorrect-prediction group had a slightly higher mean \(E_{\text{in}}\) than the correct-prediction group, but this is based on only three images and should not be over-interpreted.

Across the sample, mean \(E_{\text{in}}\) values between approximately 0.55 and 0.78 indicate that a substantial fraction of Grad-CAM energy fell outside the pseudo-lung region. This is consistent with the possibility that the model uses extra-pulmonary cues, but it may also reflect imperfect mask generation. The analysis is therefore best treated as a hypothesis-generating result, not as evidence that the model is or is not looking at the lungs.

Figure 6 summarises the exploratory results, and five representative three-panel examples are stored in `outputs/pseudo_mask_xai/`.

- `outputs/pseudo_mask_xai/fig_e_in_summary.png`
- `outputs/pseudo_mask_xai/pseudo_mask_xai_results.csv`
- `outputs/pseudo_mask_xai/pseudo_mask_xai_summary.md`

## 5. Summary of findings

1. **ConvNeXtV2-Tiny and MaxViT-Tiny performed best** on the internal three-class test set, with mean macro-F1 values of 0.8309 and 0.8305, respectively. The difference was negligible relative to seed variability.
2. **Viral pneumonia was the hardest class**, with a mean F1 of 0.6775 for the best model. The main error mode was Bacterial ↔ Viral confusion.
3. **Binary Normal vs Pneumonia discrimination was strong** (accuracy above 0.98 for the leading models), indicating that the three-class difficulty is primarily aetiological rather than a failure to detect pneumonia.
4. **MobileNetV4-Conv-Small offered the best efficiency**, but at a clear cost in macro-F1.
5. **Pseudo-mask XAI was exploratory only**. The small external sample showed moderate inside-lung energy fractions, but the pseudo-masks are not ground truth and the sample is too small for firm conclusions about model localisation.

## 6. Scope statement

All classification results in Sections 1–3 are from an internal held-out test set derived from the same data source. They are not external validation. The nine-image BDCXR-3257 sample in Section 4 is an exploratory explainability sample, not an external validation of classification performance.
