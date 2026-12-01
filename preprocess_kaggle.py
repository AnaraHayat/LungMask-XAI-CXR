"""Verify the on-the-fly preprocessing on a local or Kaggle copy.

The training script applies preprocessing while it reads each image:
optional CLAHE, grayscale -> RGB, resize to 224, train-only augmentation,
then ImageNet normalization. Nothing is written to disk except the example
figure below, so the dataset is never modified.

Local run:
    python preprocess_kaggle.py

Kaggle run:
    MANIFEST=/kaggle/input/.../manifest_clean.csv
    DATA_ROOT=/kaggle/input/.../chest_xray_pneumonia
    %run /kaggle/input/<code-dataset>/preprocess_kaggle.py

Output:
    outputs/preprocessing_kaggle.png
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KAGGLE_INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")


def find_file(name, base=None, max_depth=6):
    """Return the folder that contains 'name' under the Kaggle input folder."""
    base = base or KAGGLE_INPUT
    for dp, dn, fn in os.walk(base):
        if name in fn:
            return dp
        if dp[len(base):].count(os.sep) >= max_depth:
            dn[:] = []
    raise FileNotFoundError(f"{name} not found under {base}. Did you add it as an Input?")


def find_dataset_root(base=None, max_depth=6):
    """Return the folder that contains the original nested COVID-QU-Ex layout."""
    base = base or KAGGLE_INPUT
    key = "Lung Segmentation Data"
    for dp, dn, _ in os.walk(base):
        if key in dn and os.path.isdir(os.path.join(dp, key, key)):
            return dp
        if dp[len(base):].count(os.sep) >= max_depth:
            dn[:] = []
    raise FileNotFoundError("covidqu dataset not found. Add it as an Input in the notebook.")


def main():
    repo = Path(__file__).resolve().parent
    for path in (repo, repo / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        from dataset import CLASSES, CXRDataset, denorm
    except ImportError:
        from src.dataset import CLASSES, CXRDataset, denorm

    manifest = Path(os.environ.get("MANIFEST", "data/manifest_clean.csv"))
    root = Path(os.environ.get("DATA_ROOT", "data/chest_xray_pneumonia"))
    dataset = os.environ.get("DATASET", "chest_xray_pneumonia")
    layout = os.environ.get("LAYOUT", "local")
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)

    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    print("manifest :", manifest)
    print("data root:", root)
    print("dataset  :", dataset, "| layout:", layout)

    kw = dict(manifest=manifest, root=root, dataset=dataset,
              layout=layout, img_size=224)
    for split in ["train", "val", "test"]:
        ds = CXRDataset(split=split, train=False, **kw)
        print(f"{split:5s}: {len(ds)} images")
    train_ds = CXRDataset(split="train", train=False, **kw)
    print("\nclass counts (train):")
    print(train_ds.df.groupby("class").size().to_string())

    plain = CXRDataset(split="train", train=False, **kw)
    clahe = CXRDataset(split="train", train=False, use_clahe=True, **kw)
    aug = CXRDataset(split="train", train=True, **kw)

    x, y = plain[0]
    print(f"\ntensor: {tuple(x.shape)} {x.dtype} | min {float(x.min()):.2f} "
          f"max {float(x.max()):.2f} mean {float(x.mean()):.2f} "
          "(ImageNet-normalized)")

    # one sample from each class region of the sorted train manifest
    idx = [0, len(plain) // 3, 2 * len(plain) // 3]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for r, i in enumerate(idx):
        for c, (name, ds) in enumerate([("original", plain), ("CLAHE", clahe),
                                        ("augmented", aug)]):
            x, y = ds[i]
            axes[r, c].imshow(denorm(x))
            axes[r, c].axis("off")
            axes[r, c].set_title(f"{name} | {CLASSES[y]}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "preprocessing_kaggle.png", dpi=120)
    print("saved", out / "preprocessing_kaggle.png")
    print("Note: the Kaggle dataset is only read, never modified.")


if __name__ == "__main__":
    main()
