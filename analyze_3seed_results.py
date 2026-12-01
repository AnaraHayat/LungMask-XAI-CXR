"""Build paper-ready tables and figures from the 3-seed pneumonia results.

Inputs
------
outputs/transfer_pneumonia/results_classifiers_runs.csv
outputs/transfer_pneumonia/results_*_seed*.json
outputs/transfer_pneumonia/history_*_seed*.csv

Outputs
-------
outputs/transfer_pneumonia/analysis/
    table_primary.csv / .md
    table_per_class_best.csv / .md
    table_per_class_all_models.csv
    table_binary_normal_vs_pneumonia.csv / .md
    table_error_analysis.csv / .md
    confusion_matrices_long.csv
    confusion_matrix_mean_<model>.csv
    fig_primary_comparison.png
    fig_per_class_f1.png
    fig_confusion_<best_model>.png
    fig_training_curves.png
    fig_efficiency_tradeoff.png
    analysis_summary.json
    README.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("outputs/transfer_pneumonia")
OUT_DIR = RESULTS_DIR / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Normal", "Bacterial", "Viral"]
SEEDS = [42, 123, 2024]
MODEL_ORDER = [
    "convnextv2_tiny",
    "maxvit_tiny_tf_224",
    "deit3_small_patch16_224",
    "mobilenetv4_conv_small",
]
DISPLAY = {
    "convnextv2_tiny": "ConvNeXtV2-Tiny",
    "maxvit_tiny_tf_224": "MaxViT-Tiny",
    "deit3_small_patch16_224": "DeiT III-Small",
    "mobilenetv4_conv_small": "MobileNetV4-Conv-Small",
}
COLORS = {
    "convnextv2_tiny": "#3B6EA8",
    "maxvit_tiny_tf_224": "#D17A22",
    "deit3_small_patch16_224": "#4C9A5E",
    "mobilenetv4_conv_small": "#8A5AA8",
}
CLASS_COLORS = {
    "Normal": "#4C72B0",
    "Bacterial": "#DD8452",
    "Viral": "#55A868",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def fmt_mean_std(values: pd.Series, digits: int = 4) -> str:
    """Return 'mean +/- std' with sample standard deviation."""
    return f"{values.mean():.{digits}f} \u00b1 {values.std(ddof=1):.{digits}f}"


def md_table(df: pd.DataFrame) -> str:
    """Small Markdown table writer that does not require tabulate."""
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def read_json_records() -> list[dict]:
    records = []
    for path in sorted(RESULTS_DIR.glob("results_*_seed*_frac1.0_none_selmacro_f1.json")):
        with path.open(encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def build_detail(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        row = {
            "model": record["model"],
            "seed": int(record["seed"]),
            "epochs_run": int(record["epochs_run"]),
            "params_M": record["params_total"] / 1e6,
            "infer_ms_img": float(record["inference_ms_per_image"]),
            "accuracy": float(record["test"]["accuracy"]),
            "macro_f1": float(record["test"]["macro_f1"]),
            "macro_auc": float(record["test"]["macro_auc"]),
        }

        for class_name in CLASSES:
            class_metrics = record["per_class"][class_name]
            row[f"precision_{class_name}"] = float(class_metrics["precision"])
            row[f"recall_{class_name}"] = float(class_metrics["recall"])
            row[f"f1_{class_name}"] = float(class_metrics["f1-score"])
            row[f"support_{class_name}"] = int(class_metrics["support"])

        matrix = np.asarray(record["confusion_matrix"], dtype=int)
        for i, true_class in enumerate(CLASSES):
            for j, predicted_class in enumerate(CLASSES):
                row[f"cm_{true_class}_{predicted_class}"] = int(matrix[i, j])

        tn = matrix[0, 0]
        fp = matrix[0, 1] + matrix[0, 2]
        fn = matrix[1, 0] + matrix[2, 0]
        tp = matrix[1:, 1:].sum()
        row["binary_accuracy"] = (tp + tn) / matrix.sum()
        row["binary_sensitivity"] = tp / (tp + fn)
        row["binary_specificity"] = tn / (tn + fp)
        row["bacterial_to_viral_rate"] = matrix[1, 2] / matrix[1, :].sum()
        row["viral_to_bacterial_rate"] = matrix[2, 1] / matrix[2, :].sum()

        rows.append(row)

    detail = pd.DataFrame(rows)
    detail["model"] = pd.Categorical(detail["model"], MODEL_ORDER, ordered=True)
    detail["seed"] = pd.Categorical(detail["seed"], SEEDS, ordered=True)
    return detail.sort_values(["model", "seed"]).reset_index(drop=True)


def validate_inputs(runs: pd.DataFrame, detail: pd.DataFrame) -> None:
    expected = len(MODEL_ORDER) * len(SEEDS)
    if len(detail) != expected:
        raise ValueError(f"Expected {expected} result JSON files, found {len(detail)}")
    if len(runs) != expected:
        raise ValueError(f"Expected {expected} run rows, found {len(runs)}")

    for model in MODEL_ORDER:
        model_rows = detail[detail["model"] == model]
        if len(model_rows) != len(SEEDS):
            raise ValueError(f"{model}: expected {len(SEEDS)} seeds, found {len(model_rows)}")
        found_seeds = set(int(s) for s in model_rows["seed"])
        if found_seeds != set(SEEDS):
            raise ValueError(f"{model}: expected seeds {SEEDS}, found {sorted(found_seeds)}")
        if not (model_rows["support_Normal"] == 185).all():
            raise ValueError(f"{model}: unexpected Normal support")
        if not (model_rows["support_Bacterial"] == 455).all():
            raise ValueError(f"{model}: unexpected Bacterial support")
        if not (model_rows["support_Viral"] == 205).all():
            raise ValueError(f"{model}: unexpected Viral support")


def build_tables(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary_rows = []
    binary_rows = []
    error_rows = []
    per_class_rows = []

    for model in MODEL_ORDER:
        group = detail[detail["model"] == model]
        primary_rows.append(
            {
                "Model": DISPLAY[model],
                "Params (M)": f"{group['params_M'].mean():.2f}",
                "Accuracy": fmt_mean_std(group["accuracy"]),
                "Macro-F1": fmt_mean_std(group["macro_f1"]),
                "Macro-AUC": fmt_mean_std(group["macro_auc"]),
                "Inference (ms/img)": f"{group['infer_ms_img'].mean():.2f} \u00b1 {group['infer_ms_img'].std(ddof=1):.2f}",
                "Epochs (min-max)": f"{int(group['epochs_run'].min())}-{int(group['epochs_run'].max())}",
            }
        )

        binary_rows.append(
            {
                "Model": DISPLAY[model],
                "Binary accuracy": fmt_mean_std(group["binary_accuracy"]),
                "Sensitivity": fmt_mean_std(group["binary_sensitivity"]),
                "Specificity": fmt_mean_std(group["binary_specificity"]),
            }
        )

        error_rows.append(
            {
                "Model": DISPLAY[model],
                "Bacterial -> Viral (%)": f"{100 * group['bacterial_to_viral_rate'].mean():.1f} \u00b1 {100 * group['bacterial_to_viral_rate'].std(ddof=1):.1f}",
                "Viral -> Bacterial (%)": f"{100 * group['viral_to_bacterial_rate'].mean():.1f} \u00b1 {100 * group['viral_to_bacterial_rate'].std(ddof=1):.1f}",
                "Normal -> Pneumonia (n)": f"{group['cm_Normal_Bacterial'].mean() + group['cm_Normal_Viral'].mean():.1f} \u00b1 {np.sqrt(group['cm_Normal_Bacterial'].var(ddof=1) + group['cm_Normal_Viral'].var(ddof=1)):.1f}",
                "Pneumonia -> Normal (n)": f"{group['cm_Bacterial_Normal'].mean() + group['cm_Viral_Normal'].mean():.1f} \u00b1 {np.sqrt(group['cm_Bacterial_Normal'].var(ddof=1) + group['cm_Viral_Normal'].var(ddof=1)):.1f}",
            }
        )

        for class_name in CLASSES:
            per_class_rows.append(
                {
                    "Model": DISPLAY[model],
                    "Class": class_name,
                    "Precision": fmt_mean_std(group[f"precision_{class_name}"]),
                    "Recall": fmt_mean_std(group[f"recall_{class_name}"]),
                    "F1": fmt_mean_std(group[f"f1_{class_name}"]),
                    "Support": int(group[f"support_{class_name}"].iloc[0]),
                }
            )

    primary = pd.DataFrame(primary_rows)
    binary = pd.DataFrame(binary_rows)
    error = pd.DataFrame(error_rows)
    per_class_all = pd.DataFrame(per_class_rows)
    return primary, binary, error, per_class_all


def save_tables(
    primary: pd.DataFrame,
    binary: pd.DataFrame,
    error: pd.DataFrame,
    per_class_all: pd.DataFrame,
    best_model: str,
    detail: pd.DataFrame,
) -> pd.DataFrame:
    primary.to_csv(OUT_DIR / "table_primary.csv", index=False)
    (OUT_DIR / "table_primary.md").write_text(md_table(primary), encoding="utf-8")

    binary.to_csv(OUT_DIR / "table_binary_normal_vs_pneumonia.csv", index=False)
    (OUT_DIR / "table_binary_normal_vs_pneumonia.md").write_text(
        md_table(binary), encoding="utf-8"
    )

    error.to_csv(OUT_DIR / "table_error_analysis.csv", index=False)
    (OUT_DIR / "table_error_analysis.md").write_text(md_table(error), encoding="utf-8")

    per_class_all.to_csv(OUT_DIR / "table_per_class_all_models.csv", index=False)

    per_class_best = per_class_all[per_class_all["Model"] == DISPLAY[best_model]].copy()
    per_class_best.to_csv(OUT_DIR / "table_per_class_best.csv", index=False)
    (OUT_DIR / "table_per_class_best.md").write_text(
        md_table(per_class_best), encoding="utf-8"
    )

    confusion_rows = []
    for model in MODEL_ORDER:
        for seed in SEEDS:
            row = detail[(detail["model"] == model) & (detail["seed"] == seed)].iloc[0]
            for true_class in CLASSES:
                for predicted_class in CLASSES:
                    confusion_rows.append(
                        {
                            "model": model,
                            "seed": seed,
                            "true": true_class,
                            "predicted": predicted_class,
                            "count": int(row[f"cm_{true_class}_{predicted_class}"]),
                        }
                    )
    pd.DataFrame(confusion_rows).to_csv(
        OUT_DIR / "confusion_matrices_long.csv", index=False
    )

    for model in MODEL_ORDER:
        group = detail[detail["model"] == model]
        mean_matrix = pd.DataFrame(
            [
                [group[f"cm_{true_class}_{predicted_class}"].mean() for predicted_class in CLASSES]
                for true_class in CLASSES
            ],
            index=CLASSES,
            columns=CLASSES,
        )
        mean_matrix.index.name = "true"
        mean_matrix.columns.name = "predicted"
        mean_matrix.to_csv(OUT_DIR / f"confusion_matrix_mean_{model}.csv")

    return per_class_best


def plot_primary_comparison(detail: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(MODEL_ORDER))
    width = 0.26
    metrics = [
        ("accuracy", "Accuracy", "#4C72B0"),
        ("macro_f1", "Macro-F1", "#DD8452"),
        ("macro_auc", "Macro-AUC", "#55A868"),
    ]

    for offset, (column, label, color) in zip([-1, 0, 1], metrics):
        means = [detail[detail["model"] == model][column].mean() for model in MODEL_ORDER]
        stds = [detail[detail["model"] == model][column].std(ddof=1) for model in MODEL_ORDER]
        ax.bar(
            x + offset * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[model] for model in MODEL_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.74, 0.96)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_primary_comparison.png")
    plt.close(fig)


def plot_per_class_f1(detail: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x = np.arange(len(MODEL_ORDER))
    width = 0.25

    for offset, class_name in zip([-1, 0, 1], CLASSES):
        means = [
            detail[detail["model"] == model][f"f1_{class_name}"].mean()
            for model in MODEL_ORDER
        ]
        stds = [
            detail[detail["model"] == model][f"f1_{class_name}"].std(ddof=1)
            for model in MODEL_ORDER
        ]
        ax.bar(
            x + offset * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=class_name,
            color=CLASS_COLORS[class_name],
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[model] for model in MODEL_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Per-class F1")
    ax.set_ylim(0.50, 1.02)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_per_class_f1.png")
    plt.close(fig)


def plot_confusion(detail: pd.DataFrame, best_model: str) -> None:
    group = detail[detail["model"] == best_model]
    mean_matrix = np.array(
        [
            [group[f"cm_{true_class}_{predicted_class}"].mean() for predicted_class in CLASSES]
            for true_class in CLASSES
        ]
    )
    row_normalized = mean_matrix / mean_matrix.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(row_normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{DISPLAY[best_model]} - mean confusion matrix")

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if row_normalized[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{mean_matrix[i, j]:.1f}\n({100 * row_normalized[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Row-normalized fraction")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig_confusion_{best_model}.png")
    plt.close(fig)


def plot_training_curves(detail: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0), sharey=True)

    for ax, model in zip(axes.flat, MODEL_ORDER):
        seed_curves = []
        for seed in SEEDS:
            path = RESULTS_DIR / f"history_{model}_seed{seed}_frac1.0_none_selmacro_f1.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            history = pd.read_csv(path)
            ax.plot(
                history["epoch"],
                history["val_f1"],
                color="0.72",
                linewidth=1.0,
                alpha=0.9,
            )
            best_index = history["val_f1"].idxmax()
            ax.scatter(
                history.loc[best_index, "epoch"],
                history.loc[best_index, "val_f1"],
                s=18,
                color="0.35",
                zorder=3,
            )
            seed_curves.append(history.set_index("epoch")["val_f1"])

        mean_curve = pd.concat(seed_curves, axis=1).mean(axis=1)
        ax.plot(
            mean_curve.index,
            mean_curve.values,
            color=COLORS[model],
            linewidth=2.5,
            label="Mean across seeds",
        )
        ax.set_title(DISPLAY[model])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation macro-F1")
        ax.set_ylim(0.65, 0.90)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc="lower right")

    fig.suptitle("Validation macro-F1 during training", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_training_curves.png")
    plt.close(fig)


def plot_efficiency(detail: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for model in MODEL_ORDER:
        group = detail[detail["model"] == model]
        x = group["infer_ms_img"].mean()
        y = group["macro_f1"].mean()
        ax.scatter(x, y, s=90, color=COLORS[model], edgecolor="white", zorder=3)
        ax.annotate(
            DISPLAY[model],
            (x, y),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
        )

    ax.set_xlabel("Inference time (ms/image, T4)")
    ax.set_ylabel("Macro-F1")
    ax.set_xlim(0, max(detail["infer_ms_img"].max() * 1.18, 1.0))
    ax.set_ylim(0.76, 0.85)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_efficiency_tradeoff.png")
    plt.close(fig)


def write_readme(best_model: str) -> None:
    text = f"""# 3-seed analysis outputs

Generated by `analyze_3seed_results.py` from `outputs/transfer_pneumonia/`.

Best model by mean test macro-F1: **{DISPLAY[best_model]}**.

## Tables

- `table_primary.csv` / `.md`: mean +/- std across seeds for the four primary models.
- `table_per_class_best.csv` / `.md`: per-class precision, recall, F1, and support for the best model.
- `table_per_class_all_models.csv`: per-class metrics for every model.
- `table_binary_normal_vs_pneumonia.csv` / `.md`: derived Normal vs Pneumonia metrics.
- `table_error_analysis.csv` / `.md`: bacterial/viral confusion rates and Normal <-> Pneumonia errors.
- `confusion_matrices_long.csv`: one row per model, seed, true class, and predicted class.
- `confusion_matrix_mean_<model>.csv`: mean confusion matrix across the three seeds.

## Figures

- `fig_primary_comparison.png`: accuracy, macro-F1, and macro-AUC by model.
- `fig_per_class_f1.png`: per-class F1 by model.
- `fig_confusion_<best_model>.png`: mean confusion matrix for the best model.
- `fig_training_curves.png`: validation macro-F1 curves for all seeds.
- `fig_efficiency_tradeoff.png`: inference time versus macro-F1.

## Notes

- Values are mean +/- sample standard deviation over seeds 42, 123, and 2024.
- The test set contains 845 internal held-out images.
- The results are not external validation.
- Exploratory pseudo-mask XAI outputs are in `outputs/pseudo_mask_xai/`.
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    runs = pd.read_csv(RESULTS_DIR / "results_classifiers_runs.csv")
    records = read_json_records()
    detail = build_detail(records)
    validate_inputs(runs, detail)

    primary, binary, error, per_class_all = build_tables(detail)
    best_model = (
        detail.groupby("model", observed=True)["macro_f1"].mean().idxmax()
    )
    per_class_best = save_tables(primary, binary, error, per_class_all, best_model, detail)

    plot_primary_comparison(detail)
    plot_per_class_f1(detail)
    plot_confusion(detail, best_model)
    plot_training_curves(detail)
    plot_efficiency(detail)
    write_readme(best_model)

    best_group = detail[detail["model"] == best_model]
    summary_path = OUT_DIR / "analysis_summary.json"
    if summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    else:
        existing = {}

    summary = {
        "best_model": best_model,
        "best_model_display": DISPLAY[best_model],
        "n_runs": int(len(detail)),
        "seeds": SEEDS,
        "test_images": int(best_group["support_Normal"].iloc[0] + best_group["support_Bacterial"].iloc[0] + best_group["support_Viral"].iloc[0]),
        "best_model_metrics": {
            "accuracy": fmt_mean_std(best_group["accuracy"]),
            "macro_f1": fmt_mean_std(best_group["macro_f1"]),
            "macro_auc": fmt_mean_std(best_group["macro_auc"]),
        },
        "primary_ranking_by_macro_f1": [
            {
                "model": DISPLAY[model],
                "macro_f1": fmt_mean_std(detail[detail["model"] == model]["macro_f1"]),
            }
            for model in detail.groupby("model", observed=True)["macro_f1"]
            .mean()
            .sort_values(ascending=False)
            .index
        ],
    }
    if "pseudo_mask_xai" in existing:
        summary["pseudo_mask_xai"] = existing["pseudo_mask_xai"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Best model:", DISPLAY[best_model])
    print(primary.to_string(index=False))
    print("\nPer-class (best model):")
    print(per_class_best.to_string(index=False))
    print("\nWrote:", OUT_DIR)


if __name__ == "__main__":
    main()
