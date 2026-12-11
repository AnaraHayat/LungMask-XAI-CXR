"""Compare the training pipeline with the app pipeline on the same test images."""
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from src.dataset import CXRDataset
from src import inference as inf

KEY = "convnextv2_tiny"
ROOT = "data/chest_xray_pneumonia"      # change if your images are elsewhere
N = 200

ds = CXRDataset(manifest="data/manifest_pneumonia_split.csv", root=ROOT, split="test",
                dataset="chest_xray_pneumonia", layout="local")
idx = np.random.RandomState(0).choice(len(ds), N, replace=False)

model = inf.load_model(KEY)
ys, p_train, p_app = [], [], []
for i in idx:
    x, y = ds[i]                                   # exactly what train_classifier.py used
    xa, _ = inf.preprocess(Image.open(ds.root / ds.df.iloc[i].image))   # what the app uses
    with torch.no_grad():
        p_train.append(int(model(x.unsqueeze(0).to(inf.DEVICE)).argmax(1)))
        p_app.append(int(model(xa).argmax(1)))
    ys.append(y)

ys, p_train, p_app = map(np.array, (ys, p_train, p_app))
print("training-pipeline accuracy:", (p_train == ys).mean())
print("app-pipeline accuracy     :", (p_app == ys).mean())
print("same prediction in both   :", (p_train == p_app).mean())
print("predicted class counts [Normal, Bacterial, Viral]:", np.bincount(p_train, minlength=3))
print(confusion_matrix(ys, p_train, labels=[0, 1, 2]))