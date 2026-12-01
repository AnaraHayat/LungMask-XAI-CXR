"""Preprocessing + Dataset for chest X-ray classification.

Default classes are the Chest X-Ray Pneumonia dataset:
0 = Normal, 1 = Bacterial, 2 = Viral.

Pipeline per image (grayscale -> model input):
  1. optional CLAHE (contrast enhancement, on the grayscale image)
  2. grayscale -> 3 channels (pretrained models expect RGB)
  3. resize to img_size (default 224)
  4. train only: small rotation + zoom (0.9-1.1) + brightness/contrast jitter
     (+ optional h-flip, off by default). No denoising: noise is ~1/255, not needed.
  5. to tensor + ImageNet normalization

Works locally (layout="local") and on Kaggle (layout="kaggle", original nested folders).
For the Chest X-Ray Pneumonia data use layout="local" and
root="data/chest_xray_pneumonia"; manifest image paths are relative to that root.

Self-test:  python src/dataset.py   -> saves outputs/preprocess_check.png
(needs: pip install torch torchvision opencv-python-headless pandas pillow matplotlib)
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLASSES = ["Normal", "Bacterial", "Viral"]

_KAGGLE_DS = {"lung_seg": "Lung Segmentation Data", "infection_seg": "Infection Segmentation Data"}
_KAGGLE_SPLIT = {"train": "Train", "val": "Val", "test": "Test"}


def to_kaggle_path(rel: str) -> str:
    """'lung_seg/train/COVID-19/lung_masks/x.png' -> original nested Kaggle path."""
    ds, sp, cls, sub, name = rel.split("/")
    d = _KAGGLE_DS[ds]
    return f"{d}/{d}/{_KAGGLE_SPLIT[sp]}/{cls}/{sub.replace('_', ' ')}/{name}"


INPUT_MODES = ("full", "lung_masked", "lung_crop")


class CXRDataset(Dataset):
    def __init__(self, manifest, root, split, dataset="lung_seg", layout="local",
                 train=False, img_size=224, use_clahe=False, hflip=False,
                 return_masks=False, input_mode="full"):
        assert not (train and return_masks), "masks are for evaluation only (no augmentation)"
        assert input_mode in INPUT_MODES, f"input_mode must be one of {INPUT_MODES}"
        self.input_mode = input_mode
        df = pd.read_csv(manifest)
        if "keep" in df.columns:  # manifest_clean.csv: drop flagged images
            keep = df["keep"]
            if keep.dtype == bool:
                df = df[keep]
            else:
                df = df[keep.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})]
        self.df = df[(df.split == split) & (df.dataset == dataset)].reset_index(drop=True)
        self.root = Path(root)
        self.layout = layout
        self.size = img_size
        self.use_clahe = use_clahe
        self.return_masks = return_masks

        tf = [T.Resize((img_size, img_size))]
        if train:
            tf += [T.RandomAffine(degrees=10, scale=(0.9, 1.1)),
                   T.ColorJitter(brightness=0.2, contrast=0.2)]
            if hflip:  # off by default: flipping moves the heart to the other side
                tf.append(T.RandomHorizontalFlip())
        self.tf = T.Compose(tf + [T.ToTensor(), T.Normalize(MEAN, STD)])

    def _path(self, rel):
        return self.root / (to_kaggle_path(rel) if self.layout == "kaggle" else rel)

    def _lung_np(self, rel, hw):
        """Lung mask as a boolean array with shape hw = (height, width)."""
        if not isinstance(rel, str) or rel == "":
            raise ValueError(f"input_mode='{self.input_mode}' needs a lung mask, but one is missing")
        m = Image.open(self._path(rel)).convert("L").resize((hw[1], hw[0]), Image.NEAREST)
        return np.array(m) > 0

    def _load_mask(self, rel, box=None, hw=None):
        if not isinstance(rel, str) or rel == "":
            return torch.zeros(self.size, self.size)
        m = Image.open(self._path(rel)).convert("L")
        if box is not None:  # lung_crop: cut the mask with the same box as the image
            m = m.resize((hw[1], hw[0]), Image.NEAREST)
            y0, y1, x0, x1 = box
            m = m.crop((x0, y0, x1, y1))
        m = m.resize((self.size, self.size), Image.NEAREST)
        return torch.from_numpy((np.array(m) > 0).astype(np.float32))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        gray = np.array(Image.open(self._path(r.image)).convert("L"))
        hw, box = gray.shape, None
        if self.input_mode != "full":
            lung_np = self._lung_np(r.lung_mask, hw)
            if self.input_mode == "lung_masked":
                gray = np.where(lung_np, gray, 0).astype(np.uint8)   # outside lungs -> black
            elif lung_np.any():                                       # lung_crop
                ys, xs = np.where(lung_np)
                my = int(0.05 * (ys.max() - ys.min() + 1))            # 5% margin
                mx = int(0.05 * (xs.max() - xs.min() + 1))
                box = (max(0, ys.min() - my), min(hw[0], ys.max() + 1 + my),
                       max(0, xs.min() - mx), min(hw[1], xs.max() + 1 + mx))
                gray = gray[box[0]:box[1], box[2]:box[3]]
        if self.use_clahe:
            # create it per call: cv2.CLAHE is not picklable for DataLoader workers
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        img = self.tf(Image.fromarray(gray).convert("RGB"))
        if not self.return_masks:
            return img, int(r.label)
        lung = self._load_mask(r.lung_mask, box, hw)
        inf = self._load_mask(r.infection_mask if isinstance(r.infection_mask, str) else "", box, hw)
        return img, int(r.label), lung, inf


def denorm(x):
    m = torch.tensor(MEAN).view(3, 1, 1); s = torch.tensor(STD).view(3, 1, 1)
    return (x * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BASE = Path(__file__).resolve().parent.parent
    manifest = Path(os.environ.get("MANIFEST", BASE / "data" / "manifest_clean.csv"))
    data_root = Path(os.environ.get("DATA_ROOT", BASE / "data" / "chest_xray_pneumonia"))
    out_dir = BASE / "outputs"
    out_dir.mkdir(exist_ok=True)

    if not manifest.is_file():
        raise SystemExit(f"Missing manifest: {manifest} (run create_manifest.py first)")
    if not data_root.is_dir():
        raise SystemExit(f"Missing dataset folder: {data_root}")

    kw = dict(manifest=manifest, root=data_root, dataset="chest_xray_pneumonia",
              layout="local")
    plain = CXRDataset(**kw, split="train", train=False)
    clahe = CXRDataset(**kw, split="train", train=False, use_clahe=True)
    aug = CXRDataset(**kw, split="train", train=True)
    val = CXRDataset(**kw, split="val", train=False)
    test = CXRDataset(**kw, split="test", train=False)

    print(f"classes: {CLASSES}")
    print(f"images -> train {len(plain)} | val {len(val)} | test {len(test)}")
    print("train class counts:")
    print(plain.df.groupby("class_name").size().to_string())

    # Three examples spread across the training manifest.
    n = len(plain)
    idx = sorted(set([0, n // 2, n - 1]))
    fig, ax = plt.subplots(len(idx), 3, figsize=(9, 3 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        for c, (name, ds) in enumerate([("original", plain), ("CLAHE", clahe),
                                        ("augmented", aug)]):
            x, y = ds[i]
            ax[r, c].imshow(denorm(x)); ax[r, c].axis("off")
            ax[r, c].set_title(f"{name} | {CLASSES[y]}", fontsize=9)
    plt.tight_layout(); plt.savefig(out_dir / "preprocess_check.png", dpi=120)

    x, y = plain[0]
    print("image tensor:", tuple(x.shape), "dtype", x.dtype,
          f"min {x.min():.2f} max {x.max():.2f}")
    print("Saved", out_dir / "preprocess_check.png")
