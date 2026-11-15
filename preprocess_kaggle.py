"""Verify the on-the-fly preprocessing on the Kaggle copy of COVID-QU-Ex.

The training script applies preprocessing while it reads each image:
optional CLAHE, grayscale -> RGB, resize to 224, train-only augmentation,
then ImageNet normalization. Nothing is written to disk except the example
figure below, so the original Kaggle dataset is never modified.

Run on Kaggle:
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
    code_dir = find_file("dataset.py")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from dataset import CLASSES, CXRDataset, denorm

    manifest = os.path.join(find_file("manifest_clean.csv"), "manifest_clean.csv")
    root = find_dataset_root()
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)

    print("manifest :", manifest)
    print("data root:", root)

    kw = dict(manifest=manifest, root=root, dataset="lung_seg",
              layout="kaggle", img_size=224)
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
