"""Check that the app's pipeline reproduces the paper's accuracy (~0.83)."""
import pandas as pd
from pathlib import Path
from PIL import Image
from src import ensemble as ens
from src import inference as inf

DATA_ROOT = Path("data/chest_xray_pneumonia")   # change if your images are elsewhere
KEY = "convnextv2_tiny"
N = 200

df = pd.read_csv("data/manifest_pneumonia_split.csv")
df = df[(df.split == "test") & (df.keep == True)].sample(N, random_state=0)

if ens.is_ready():
    models = ens.load_ensemble()
    ok = 0
    for _, r in df.iterrows():
        pil = Image.open(DATA_ROOT / r.image)
        ok += ens.predict(pil, models=models)["pred"] == int(r.label)
    print(f"ensemble accuracy on {N} test images: {ok / N:.3f}  (paper ensemble: 0.841)")
else:
    model = inf.load_model(KEY)
    ok = 0
    for _, r in df.iterrows():
        pil = Image.open(DATA_ROOT / r.image)
        ok += inf.predict(pil, KEY, model=model)["pred"] == int(r.label)
    print(f"accuracy on {N} test images: {ok / N:.3f}  (paper: about 0.83)")
    print("ensemble not checked: missing", ", ".join(ens.missing_members()))
