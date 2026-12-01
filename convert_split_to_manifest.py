"""Convert a split CSV into this repo's manifest format.

Input:
    data/split_pneumonia.csv
    data/chest_xray_pneumonia/train/{NORMAL,BACTERIAL,VIRAL}/*.jpeg

Output:
    data/manifest_pneumonia_split.csv

The split is group-safe (same patient / identical image stays in one split)
and uses 70 / 15 / 15.  It has a much larger test set than the current
40-image official test folder, so it is the recommended split for experiments.

Run:
    python convert_split_to_manifest.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SPLIT_CSV = Path(os.environ.get(
    "SPLIT_CSV", BASE / "data" / "split_pneumonia.csv"))
DATA_ROOT = Path(os.environ.get("DATA_ROOT", BASE / "data" / "chest_xray_pneumonia"))
OUT = Path(os.environ.get("MANIFEST", BASE / "data" / "manifest_pneumonia_split.csv"))

CLASS_NAMES = {0: "Normal", 1: "Bacterial", 2: "Viral"}


def main() -> None:
    if not SPLIT_CSV.is_file():
        raise SystemExit(f"Missing split file: {SPLIT_CSV}")
    if not DATA_ROOT.is_dir():
        raise SystemExit(f"Missing dataset folder: {DATA_ROOT}")

    df = pd.read_csv(SPLIT_CSV)
    required = {"path", "class", "label", "split"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise SystemExit(f"split CSV is missing columns: {sorted(missing_cols)}")

    # extra_test / dropped_overlap are deliberately not used for training.
    df = df[df["split"].isin(["train", "val", "test"])].copy()
    df["label"] = df["label"].astype(int)

    bad_labels = sorted(set(df["label"]) - set(CLASS_NAMES))
    if bad_labels:
        raise SystemExit(f"Unexpected labels: {bad_labels}. Expected 0/1/2.")

    # The split paths are already relative to the dataset root.
    missing_files = [p for p in df["path"] if not (DATA_ROOT / p).is_file()]
    if missing_files:
        print(f"WARNING: {len(missing_files)} files listed in the split were not found.")
        print("First missing paths:")
        for p in missing_files[:10]:
            print("  ", p)
        print("Check that DATA_ROOT points to the folder containing train/.")
        if len(missing_files) > 50:
            raise SystemExit("Too many missing files; aborting.")

    out = pd.DataFrame({
        "dataset": "chest_xray_pneumonia",
        "split": df["split"].values,
        "class": df["label"].values,
        "label": df["label"].values,
        "class_name": df["label"].map(CLASS_NAMES).values,
        "image": df["path"].values,
        "issues": "",
        "keep": True,
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(f"Wrote {OUT}")
    print(f"rows: {len(out)}")
    print("\nrows per split:")
    print(out["split"].value_counts().reindex(["train", "val", "test"]).to_string())
    print("\nrows per split and class:")
    print(pd.crosstab(out["split"], out["class_name"]).reindex(["train", "val", "test"]).to_string())
    print("\nimage paths are relative to:", DATA_ROOT)


if __name__ == "__main__":
    main()
