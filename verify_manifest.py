"""Quick check that the manifest and CXRDataset work with the new dataset.

Run:
    python verify_manifest.py
"""
import os
from pathlib import Path
import sys

import pandas as pd

BASE = Path(__file__).resolve().parent
for path in (BASE, BASE / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from dataset import CLASSES, CXRDataset  # noqa: E402
except ImportError:
    from src.dataset import CLASSES, CXRDataset  # noqa: E402

MANIFEST = Path(os.environ.get("MANIFEST", BASE / "data" / "manifest_clean.csv"))
DATA_ROOT = Path(os.environ.get("DATA_ROOT", BASE / "data" / "chest_xray_pneumonia"))

if not MANIFEST.is_file():
    raise SystemExit(f"Missing manifest: {MANIFEST}\nRun create_manifest.py first.")
if not DATA_ROOT.is_dir():
    raise SystemExit(f"Missing dataset folder: {DATA_ROOT}")

df = pd.read_csv(MANIFEST)
print(f"manifest: {MANIFEST}")
print(f"rows: {len(df)}")
print(f"columns: {df.columns.tolist()}")
print("\nrows per split:")
print(df["split"].value_counts().reindex(["train", "val", "test"]).to_string())
print("\nrows per split and class:")
print(pd.crosstab(df["split"], df["class_name"]).reindex(["train", "val", "test"]).to_string())
print(f"\nclasses: {CLASSES}")

kw = dict(manifest=MANIFEST, root=DATA_ROOT, dataset="chest_xray_pneumonia",
          layout="local", return_masks=False)

for split in ["train", "val", "test"]:
    ds = CXRDataset(split=split, train=False, **kw)
    if len(ds) == 0:
        raise SystemExit(f"Dataset split '{split}' is empty. Check the manifest.")
    print(f"\n{split}: {len(ds)} samples")
    for i in range(min(3, len(ds))):
        img, label = ds[i]
        print(f"  sample {i}: label={label} ({CLASSES[label]}), shape={tuple(img.shape)}")

print("\nVerification passed: manifest paths and image loading work.")
