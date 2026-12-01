"""Summarise the exploratory pseudo-mask XAI results.

Input
-----
outputs/pseudo_mask_xai/pseudo_mask_xai_results.csv

Outputs
-------
outputs/pseudo_mask_xai/pseudo_mask_xai_summary.csv
outputs/pseudo_mask_xai/pseudo_mask_xai_summary.md
outputs/pseudo_mask_xai/fig_e_in_summary.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

XAI_DIR = Path("outputs/pseudo_mask_xai")
RESULTS = XAI_DIR / "pseudo_mask_xai_results.csv"
ANALYSIS_JSON = Path("outputs/transfer_pneumonia/analysis/analysis_summary.json")

CLASS_ORDER = ["Normal", "Bacterial", "Viral"]
COLORS = {"Normal": "#4C72B0", "Bacterial": "#DD8452", "Viral": "#55A868"}


def md_table(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    df = pd.read_csv(RESULTS)

    true_norm = (
        df["true_class"]
        .str.replace("Pneumonia ", "", regex=False)
        .str.strip()
        .str.title()
    )
    df["true_label"] = true_norm
    df["correct"] = df["true_label"].str.lower() == df["predicted_class"].str.lower()

    by_class = (
        df.groupby("predicted_class")["E_in"]
        .agg(["mean", "std", "count"])
        .reindex(CLASS_ORDER)
        .reset_index()
        .rename(columns={"predicted_class": "Predicted class"})
    )
    by_class[["mean", "std"]] = by_class[["mean", "std"]].round(4)

    by_correct = (
        df.groupby("correct")["E_in"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"correct": "Correct prediction"})
    )
    by_correct[["mean", "std"]] = by_correct[["mean", "std"]].round(4)

    by_class.to_csv(XAI_DIR / "pseudo_mask_xai_summary.csv", index=False)
    (XAI_DIR / "pseudo_mask_xai_summary.md").write_text(
        "# Pseudo-mask XAI summary\n\n"
        "Exploratory analysis only. Masks were generated with CLAHE + Otsu; "
        "they are not ground-truth lung annotations.\n\n"
        "## Inside-lung energy fraction by predicted class\n\n"
        + md_table(by_class)
        + "\n## Inside-lung energy fraction by correctness\n\n"
        + md_table(by_correct),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    ax = axes[0]
    x = np.arange(len(by_class))
    ax.bar(
        x,
        by_class["mean"],
        yerr=by_class["std"],
        capsize=3,
        color=[COLORS[c] for c in by_class["Predicted class"]],
        edgecolor="white",
    )
    for i, row in by_class.iterrows():
        vals = df.loc[df["predicted_class"] == row["Predicted class"], "E_in"]
        ax.scatter(
            np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)),
            vals,
            s=22,
            color="black",
            alpha=0.65,
            zorder=3,
        )
        ax.text(i, 1.02, f"n={int(row['count'])}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(by_class["Predicted class"])
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Inside-lung energy fraction (E_in)")
    ax.set_title("By predicted class")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    labels = ["Incorrect", "Correct"]
    values = []
    for correct in [False, True]:
        row = by_correct[by_correct["Correct prediction"] == correct]
        values.append(row["mean"].iloc[0] if not row.empty else np.nan)
    ax.bar(
        [0, 1],
        values,
        color=["#C44E52", "#55A868"],
        edgecolor="white",
    )
    for correct, xpos in [(False, 0), (True, 1)]:
        vals = df.loc[df["correct"] == correct, "E_in"]
        ax.scatter(
            np.full(len(vals), xpos) + np.linspace(-0.07, 0.07, len(vals)),
            vals,
            s=22,
            color="black",
            alpha=0.65,
            zorder=3,
        )
        ax.text(xpos, 1.02, f"n={len(vals)}", ha="center", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Inside-lung energy fraction (E_in)")
    ax.set_title("By prediction correctness")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Exploratory pseudo-mask Grad-CAM analysis", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(XAI_DIR / "fig_e_in_summary.png", dpi=300)
    plt.close(fig)

    summary = {
        "n_images": int(len(df)),
        "accuracy_on_sample": round(float(df["correct"].mean()), 4),
        "by_predicted_class": {
            row["Predicted class"]: {
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "n": int(row["count"]),
            }
            for _, row in by_class.iterrows()
        },
        "by_correctness": {
            ("correct" if bool(row["Correct prediction"]) else "incorrect"): {
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "n": int(row["count"]),
            }
            for _, row in by_correct.iterrows()
        },
        "mask_method": "CLAHE + Otsu threshold + largest contour",
        "note": "Pseudo-masks, not ground-truth lung annotations; exploratory only.",
    }

    if ANALYSIS_JSON.is_file():
        analysis = json.loads(ANALYSIS_JSON.read_text(encoding="utf-8"))
    else:
        analysis = {}
    analysis["pseudo_mask_xai"] = summary
    ANALYSIS_JSON.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    print(by_class.to_string(index=False))
    print()
    print(by_correct.to_string(index=False))
    print("\nWrote:", XAI_DIR)


if __name__ == "__main__":
    main()
