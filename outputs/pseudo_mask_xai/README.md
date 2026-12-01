# Exploratory pseudo-mask XAI outputs

Generated from a nine-image sample of BDCXR-3257 (three images per class).

The dataset provides no ground-truth lung masks. The masks used here are **pseudo-masks** produced with CLAHE, Otsu thresholding, and largest-contour selection. They are not expert annotations.

## Files

- `pseudo_mask_xai_results.csv`: one row per sampled image with true class, predicted class, and inside-lung energy fraction.
- `pseudo_mask_xai_summary.csv`: mean, standard deviation, and count of `E_in` by predicted class and by prediction correctness.
- `pseudo_mask_xai_summary.md`: Markdown version of the summary.
- `fig_e_in_summary.png`: summary figure.
- `xai_*.png`: five representative three-panel examples (original image, Grad-CAM overlay, pseudo-mask). The full nine-image result set is retained in the CSV; only five examples are stored in the repository to keep it lightweight.

## Metric

\[
E_{\text{in}} = \frac{\sum_{i,j}\max(H_{ij},0)\,M_{ij}}{\sum_{i,j}\max(H_{ij},0)}
\]

where \(H\) is the Grad-CAM heatmap and \(M\) is the binary pseudo-mask.

## Caveat

This analysis is exploratory. It does not establish that the model looks at the lungs, because the masks are generated rather than annotated. It is intended as a hypothesis-generating check and as a template for future evaluation with expert lung masks.
