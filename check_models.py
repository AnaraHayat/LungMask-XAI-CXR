import numpy as np
import torch
from PIL import Image

from src import ensemble as ens
from src import inference as inf
from src.dataset import CXRDataset

ds = CXRDataset(manifest="data/manifest_pneumonia_split.csv", root="data/chest_xray_pneumonia",
                split="test", dataset="chest_xray_pneumonia", layout="local")
idx = np.random.RandomState(0).choice(len(ds), 100, replace=False)

for key in inf.MODEL_INFO:
    p = inf.find_checkpoint(key)
    if p is None:
        print(key, "-> no file in models/")
        continue
    model = inf.load_model(key)
    preds, ys = [], []
    for i in idx:
        x, y = ds[i]
        with torch.no_grad():
            preds.append(int(model(x.unsqueeze(0).to(inf.DEVICE)).argmax(1)))
        ys.append(y)
    preds, ys = np.array(preds), np.array(ys)
    print(f"{key:26s} {p.name}  {p.stat().st_size / 1e6:6.1f} MB  "
          f"acc {np.mean(preds == ys):.2f}  predicted counts {np.bincount(preds, minlength=3)}")

if ens.is_ready():
    models = ens.load_ensemble()
    preds, ys = [], []
    for i in idx:
        row = ds.df.iloc[i]
        pil = Image.open(ds._path(row.image))
        preds.append(ens.predict(pil, models=models)["pred"])
        ys.append(int(row.label))
    preds, ys = np.array(preds), np.array(ys)
    print(f"{'ensemble':26s} {' '.join(ens.ENSEMBLE_KEYS)}  "
          f"acc {np.mean(preds == ys):.2f}  predicted counts {np.bincount(preds, minlength=3)}")
else:
    print("ensemble -> missing", ", ".join(ens.missing_members()))
