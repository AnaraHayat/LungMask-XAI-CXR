"""Train COVID-19 / Non-COVID / Normal classifiers on Kaggle (Phase 1).

What this script does
---------------------
* Trains one or more timm models with one or more random seeds.
  The default comparison is ResNet50, DenseNet201, MaxViT-Tiny and
  MobileNetV2, with 3 seeds each.
* Uses the existing preprocessing on the fly (dataset.py): optional CLAHE,
  grayscale to RGB, resize to 224, train-only augmentation, ImageNet
  normalization. No preprocessed copy of the images is written to disk.
* Saves, for every run, a JSON with per-class precision/recall/F1, the
  confusion matrix, macro AUC, parameter count, inference time per image and
  the path of the best checkpoint.
* Saves a history CSV and a curves/confusion-matrix PNG per run.
* Builds outputs/results_classifiers.csv with mean +/- std over the seeds.
* Supports three fine-tuning modes: full fine-tuning ("none"), frozen
  backbone ("head"), and gradual unfreezing ("gradual").

Kaggle setup
------------
Attach the COVID-QU-Ex dataset and a small code dataset that contains
dataset.py, manifest_clean.csv and this file. Turn the GPU and Internet on.

    !pip install -q timm
    %run /kaggle/input/<code-dataset>/train_classifier.py

To choose a subset without editing this file, set environment variables in a
notebook cell BEFORE %run (they are read at import time):

    import os
    os.environ["MODELS"] = "convnext_tiny"
    os.environ["SEEDS"] = "42"
    os.environ["FREEZE_MODE"] = "gradual"

Local smoke test (tiny fake images, no dataset, no pretrained download):

    SMOKE=1 python train_classifier.py        (Windows: $env:SMOKE="1"; python train_classifier.py)

The test split is touched exactly once, after training and model selection.
"""
import json
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ======================= CONFIG (edit here) =======================
MODELS = [m.strip() for m in os.environ.get(
    "MODELS", "resnet50,densenet201,maxvit_tiny_tf_224,mobilenetv2_100").split(",") if m.strip()]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,123,2024").split(",") if s.strip()]

# batch size per model (T4 16 GB); override all with BATCH=<int>
BATCH_BY_MODEL = {"resnet50": 64, "densenet201": 32, "maxvit_tiny_tf_224": 32,
                  "mobilenetv2_100": 128}
BATCH = int(os.environ.get("BATCH", "0")) or None

EPOCHS = int(os.environ.get("EPOCHS", "10"))
LR = float(os.environ.get("LR", "1e-4"))
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
USE_CLAHE = os.environ.get("USE_CLAHE", "0") == "1"
TRAIN_FRACTION = float(os.environ.get("TRAIN_FRACTION", "1.0"))
PATIENCE = int(os.environ.get("PATIENCE", "3"))
IMG = int(os.environ.get("IMG", "224"))
# checkpoint selection metric on the validation split:
# "accuracy" (Phase 1 default), "macro_f1", or "normal_noncovid"
# (lowest combined Normal -> Non-COVID + Non-COVID -> Normal error count).
SELECT_METRIC = os.environ.get("SELECT_METRIC", "accuracy").strip().lower()

# fine-tuning mode: "none" (all weights), "head" (classifier only),
# or "gradual" (head -> last stage(s) -> all, at a lower LR).
# FREEZE_MODES accepts a comma-separated list, e.g. "none,head,gradual".
FREEZE_MODE = os.environ.get("FREEZE_MODE", "none").strip().lower()
FREEZE_MODES = [m.strip().lower() for m in
                os.environ.get("FREEZE_MODES", FREEZE_MODE).split(",") if m.strip()]
FREEZE_EPOCHS = int(os.environ.get("FREEZE_EPOCHS", "2"))       # head-only epochs
GRADUAL_EPOCHS = int(os.environ.get("GRADUAL_EPOCHS", "2"))     # last-stage epochs
GRADUAL_STAGES = int(os.environ.get("GRADUAL_STAGES", "1"))     # how many stages to unfreeze first
UNFREEZE_LR_MULT = float(os.environ.get("UNFREEZE_LR_MULT", "0.1"))

# model input: "full" (whole X-ray), "lung_masked" (outside the lungs set to black)
# or "lung_crop" (cropped to the lung bounding box). The last two use the lung masks.
INPUT_MODE = os.environ.get("INPUT_MODE", "full").strip().lower()
# ===================================================================


# ---------------------------------------------------------------- smoke mode
SMOKE = os.environ.get("SMOKE", "0") == "1"
OUT = Path(os.environ.get("OUT_DIR", "outputs"))
NUM_WORKERS = 0 if SMOKE else 4

if SMOKE:  # tiny fake data + a small untrained model so the whole file can be tested locally
    MODELS = [m.strip() for m in os.environ.get("SMOKE_MODELS", "resnet18").split(",")]
    SEEDS = [int(s) for s in os.environ.get("SMOKE_SEEDS", "0").split(",")]
    EPOCHS = int(os.environ.get("SMOKE_EPOCHS", "1"))
    IMG = int(os.environ.get("SMOKE_IMG", "64"))
    BATCH = int(os.environ.get("SMOKE_BATCH", "8"))
    FREEZE_MODES = [m.strip() for m in
                    os.environ.get("SMOKE_FREEZE_MODES", "none").split(",") if m.strip()]
    OUT = Path(tempfile.mkdtemp(prefix="cxr_smoke_out_"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


# ------------------------------------------------------------- fake data
def make_fake_data():
    """Create a few random images/masks and a manifest for the local smoke test."""
    from PIL import Image

    root = Path(tempfile.mkdtemp(prefix="cxr_smoke_data_"))
    rng = np.random.default_rng(0)
    rows = []
    for split, n in [("train", 12), ("val", 6), ("test", 6)]:
        for i in range(n):
            cls = ["COVID-19", "Non-COVID", "Normal"][i % 3]
            base = root / "lung_seg" / split / cls
            (base / "images").mkdir(parents=True, exist_ok=True)
            (base / "lung_masks").mkdir(parents=True, exist_ok=True)
            name = f"fake_{i}.png"
            Image.fromarray(rng.integers(0, 255, (IMG, IMG), dtype=np.uint8)).save(base / "images" / name)
            mask = np.zeros((IMG, IMG), dtype=np.uint8)
            mask[IMG // 4:3 * IMG // 4, IMG // 4:3 * IMG // 4] = 255
            Image.fromarray(mask).save(base / "lung_masks" / name)
            rows.append({
                "dataset": "lung_seg", "split": split, "class": cls,
                "label": ["COVID-19", "Non-COVID", "Normal"].index(cls),
                "image": (base / "images" / name).relative_to(root).as_posix(),
                "lung_mask": (base / "lung_masks" / name).relative_to(root).as_posix(),
                "infection_mask": "", "issues": "", "keep": True,
            })
    manifest = root / "manifest_clean.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return str(manifest), str(root)


# ------------------------------------------------------------- model helpers
def classifier_module(model):
    """The final classification layer of a timm model."""
    try:
        return model.get_classifier()
    except AttributeError:
        return model.head


def backbone_stages(model):
    """Top-level backbone blocks, newest-to-oldest order (works for CNN and ViT)."""
    stages = getattr(model, "stages", None)
    if stages is not None:
        return list(stages)
    head = classifier_module(model)
    # fallback for models without .stages: keep child modules that have weights
    return [m for m in model.children() if m is not head and any(True for _ in m.parameters())]


def set_trainable(model, mode: str) -> None:
    """mode: 'head' (classifier only), 'last' (head + last stages), 'all'."""
    head = classifier_module(model)
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    if mode == "last":
        for block in backbone_stages(model)[-GRADUAL_STAGES:]:
            for p in block.parameters():
                p.requires_grad = True
    elif mode == "all":
        for p in model.parameters():
            p.requires_grad = True


def frozen_bn_eval(model) -> None:
    """Keep BatchNorm statistics fixed for frozen blocks (call after model.train())."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def new_opt_sched(model, lr, epochs_left):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_left))
    return opt, sched


# ------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, loader, crit):
    """Return loss, accuracy, macro F1, macro AUC, probabilities and labels."""
    from sklearn.metrics import accuracy_score, f1_score

    model.eval()
    probs, labels, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(x)
            loss_sum += crit(out, y).item() * len(y)
        probs.append(out.float().softmax(1).cpu())
        labels.append(y.cpu())
    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    preds = probs.argmax(1)
    normal_as_noncovid = int(((labels == 2) & (preds == 1)).sum())
    noncovid_as_normal = int(((labels == 1) & (preds == 2)).sum())

    auc = float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, probs, multi_class="ovr",
                                  average="macro", labels=[0, 1, 2]))
    except Exception:
        pass
    return {
        "loss": loss_sum / len(labels),
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "macro_auc": auc,
        "normal_as_noncovid": normal_as_noncovid,
        "noncovid_as_normal": noncovid_as_normal,
        "normal_noncovid_total": normal_as_noncovid + noncovid_as_normal,
        "probs": probs,
        "labels": labels,
    }


def selection_score(val):
    """Validation score used to choose the checkpoint.

    The default reproduces Phase 1 (validation accuracy). For the error-focused
    fine-tuning sweep, set SELECT_METRIC=normal_noncovid so the lowest combined
    Normal <-> Non-COVID error count wins, with accuracy as the tie-breaker.
    """
    if SELECT_METRIC == "normal_noncovid":
        return (-val["normal_noncovid_total"], val["accuracy"])
    if SELECT_METRIC == "macro_f1":
        return (val["macro_f1"], val["accuracy"])
    return (val["accuracy"],)


@torch.no_grad()
def measure_inference_ms(model, loader, repeats=10):
    """Forward-pass time per image (ms), excluding data loading, with warm-up."""
    model.eval()
    x, _ = next(iter(loader))
    x = x.to(dev, non_blocking=True)
    for _ in range(3):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    for _ in range(repeats):
        model(x)
        n += x.size(0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n


def per_class_metrics(labels, probs):
    from sklearn.metrics import classification_report, confusion_matrix

    preds = probs.argmax(1)
    report = classification_report(labels, preds, labels=[0, 1, 2],
                                   target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    per_class = {}
    for c in CLASSES:
        per_class[c] = {
            "precision": float(report[c]["precision"]),
            "recall": float(report[c]["recall"]),
            "f1-score": float(report[c]["f1-score"]),
            "support": int(report[c]["support"]),
        }
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    return per_class, cm


# ------------------------------------------------------------- one run
def train_one(model_name, seed, freeze_mode, manifest, root, layout):
    """Train, select on validation, evaluate once on test, save artifacts."""
    import timm
    from sklearn.metrics import confusion_matrix

    global OUT
    set_seed(seed)
    tag = f"{model_name}_seed{seed}_frac{TRAIN_FRACTION}_{freeze_mode}"
    if USE_CLAHE:
        tag += "_clahe"
    if SELECT_METRIC != "accuracy":
        tag += f"_sel{SELECT_METRIC}"
    if INPUT_MODE != "full":
        tag += f"_{INPUT_MODE}"
    batch = BATCH or BATCH_BY_MODEL.get(model_name, 32)

    print("\n" + "=" * 78)
    print(f"RUN {tag} | batch {batch} | train fraction {TRAIN_FRACTION} | select {SELECT_METRIC}")
    print("=" * 78)

    kw = dict(manifest=manifest, root=root, dataset="lung_seg", layout=layout,
              img_size=IMG, use_clahe=USE_CLAHE, input_mode=INPUT_MODE)
    ds_tr = CXRDataset(split="train", train=True, **kw)
    ds_va = CXRDataset(split="val", train=False, **kw)
    ds_te = CXRDataset(split="test", train=False, **kw)

    if TRAIN_FRACTION < 1.0:  # same share of every class; val/test stay full
        ds_tr.df = pd.concat([g.sample(frac=TRAIN_FRACTION, random_state=seed)
                              for _, g in ds_tr.df.groupby("label")]).reset_index(drop=True)
    print(f"images -> train {len(ds_tr)} | val {len(ds_va)} | test {len(ds_te)}")

    dl = dict(num_workers=NUM_WORKERS, pin_memory=(dev.type == "cuda"),
              persistent_workers=NUM_WORKERS > 0)
    tr_loader = DataLoader(ds_tr, batch, shuffle=True, drop_last=True, **dl)
    va_loader = DataLoader(ds_va, batch, shuffle=False, **dl)
    te_loader = DataLoader(ds_te, batch, shuffle=False, **dl)

    model = timm.create_model(model_name, pretrained=not SMOKE,
                              num_classes=len(CLASSES)).to(dev)
    params_total = sum(p.numel() for p in model.parameters())
    print(f"parameters: {params_total / 1e6:.2f} M | device {dev}")

    if freeze_mode == "none":
        set_trainable(model, "all")
        stage = "all"
    else:
        set_trainable(model, "head")
        stage = "head"
    opt, sched = new_opt_sched(model, LR, EPOCHS)

    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best_acc, best_nn, best_score, bad, history = 0.0, None, (-float("inf"), -float("inf")), 0, []
    ckpt = OUT / f"best_{tag}.pt"
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        # ---- gradual unfreezing: head -> last stage(s) -> all ----
        if freeze_mode == "gradual":
            if ep == FREEZE_EPOCHS + 1:
                set_trainable(model, "last")
                opt, sched = new_opt_sched(model, LR * UNFREEZE_LR_MULT, EPOCHS - ep + 1)
                stage, bad = "last", 0
                print(f"  -> unfroze the last {GRADUAL_STAGES} stage(s), lr {LR * UNFREEZE_LR_MULT:g}")
            elif ep == FREEZE_EPOCHS + GRADUAL_EPOCHS + 1:
                set_trainable(model, "all")
                opt, sched = new_opt_sched(model, LR * UNFREEZE_LR_MULT, EPOCHS - ep + 1)
                stage, bad = "all", 0
                print(f"  -> unfroze all layers, lr {LR * UNFREEZE_LR_MULT:g}")

        model.train()
        frozen_bn_eval(model)
        tl, tc, tn = 0.0, 0, 0
        for x, y in tr_loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)

        sched.step()
        val = evaluate(model, va_loader, crit)
        history.append(dict(epoch=ep, stage=stage, lr=opt.param_groups[0]["lr"],
                            train_loss=tl / tn, train_acc=tc / tn,
                            val_loss=val["loss"], val_acc=val["accuracy"],
                            val_f1=val["macro_f1"],
                            val_normal_noncovid=val["normal_noncovid_total"]))
        print(f"ep {ep:02d} [{stage:5s}] | train loss {tl/tn:.3f} acc {tc/tn:.3f} | "
              f"val loss {val['loss']:.3f} acc {val['accuracy']:.3f} f1 {val['macro_f1']:.3f} "
              f"nn {val['normal_noncovid_total']} | {(time.time()-t0)/60:.1f} min")

        score = selection_score(val)
        if score > best_score:
            best_score, best_acc = score, val["accuracy"]
            best_nn = val["normal_noncovid_total"]
            bad = 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping")
                break

    pd.DataFrame(history).to_csv(OUT / f"history_{tag}.csv", index=False)

    # ---------------- final TEST evaluation (run once) ----------------
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    test = evaluate(model, te_loader, crit)
    per_class, cm = per_class_metrics(test["labels"], test["probs"])
    infer_ms = measure_inference_ms(model, te_loader)
    params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n================ TEST RESULTS ================")
    print(f"run {tag} | accuracy {test['accuracy']:.4f} | macro F1 {test['macro_f1']:.4f} "
          f"| macro AUC {test['macro_auc']:.4f}")
    from sklearn.metrics import classification_report
    print(classification_report(test["labels"], test["probs"].argmax(1),
                                target_names=CLASSES, digits=4))
    print("confusion matrix (rows = true, cols = predicted):\n", cm)
    print(f"Normal -> Non-COVID: {cm[2, 1]} | Non-COVID -> Normal: {cm[1, 2]} "
          f"(total {cm[2, 1] + cm[1, 2]}, "
          f"{(cm[2, 1] + cm[1, 2]) / len(test['labels']) * 100:.2f}% of test)")
    print(f"inference: {infer_ms:.2f} ms/image | params {params_total / 1e6:.2f} M | "
          f"checkpoint {ckpt}")

    result = {
        "model": model_name, "seed": seed, "tag": tag,
        "freeze_mode": freeze_mode, "clahe": USE_CLAHE,
        "train_fraction": TRAIN_FRACTION, "batch": batch, "lr": LR,
        "select_metric": SELECT_METRIC, "input_mode": INPUT_MODE,
        "train_images": len(ds_tr), "val_images": len(ds_va), "test_images": len(ds_te),
        "epochs_run": len(history), "best_val_acc": best_acc,
        "best_val_normal_noncovid": best_nn,
        "params_total": int(params_total), "params_trainable": int(params_trainable),
        "inference_ms_per_image": float(infer_ms),
        "test": {"accuracy": float(test["accuracy"]),
                 "macro_f1": float(test["macro_f1"]),
                 "macro_auc": float(test["macro_auc"]),
                 "loss": float(test["loss"])},
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "normal_as_noncovid": int(cm[2, 1]),
        "noncovid_as_normal": int(cm[1, 2]),
        "checkpoint": str(ckpt),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(OUT / f"results_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # ---------------- curves + confusion matrix ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    h = pd.DataFrame(history)
    ax[0].plot(h.epoch, h.train_loss, label="train")
    ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc, label="train")
    ax[1].plot(h.epoch, h.val_acc, label="val")
    ax[1].set_title("accuracy"); ax[1].legend()
    ax[2].plot(h.epoch, h.val_normal_noncovid, marker="o")
    ax[2].set_title("val Normal <-> Non-COVID errors")
    ax[2].set_xlabel("epoch")
    ax[3].imshow(cm, cmap="Blues")
    ax[3].set_xticks(range(3)); ax[3].set_xticklabels(CLASSES, rotation=20)
    ax[3].set_yticks(range(3)); ax[3].set_yticklabels(CLASSES)
    for i in range(3):
        for j in range(3):
            ax[3].text(j, i, cm[i, j], ha="center", va="center")
    ax[3].set_title("confusion matrix (test)")
    fig.suptitle(tag, fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT / f"curves_{tag}.png", dpi=110)
    plt.close(fig)

    # free GPU memory before the next run
    del model, opt, tr_loader, va_loader, te_loader
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ------------------------------------------------------------- aggregation
def _mean_std(series):
    m = float(series.mean())
    s = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    return m, s


def aggregate_results(out_dir):
    """Collect all results_*.json files and write the run table + mean/std table."""
    rows = []
    for p in sorted(Path(out_dir).glob("results_*.json")):
        if p.name.startswith("results_classifiers"):
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        pc = r["per_class"]
        rows.append({
            "model": r["model"], "seed": r["seed"], "freeze_mode": r["freeze_mode"],
            "select_metric": r.get("select_metric", "accuracy"),
            "input_mode": r.get("input_mode", "full"),
            "clahe": r["clahe"], "train_fraction": r["train_fraction"],
            "train_images": r["train_images"], "epochs_run": r["epochs_run"],
            "params_M": r["params_total"] / 1e6,
            "accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"],
            "macro_auc": r["test"]["macro_auc"],
            "infer_ms_img": r["inference_ms_per_image"],
            "f1_covid": pc["COVID-19"]["f1-score"],
            "f1_noncovid": pc["Non-COVID"]["f1-score"],
            "f1_normal": pc["Normal"]["f1-score"],
            "recall_covid": pc["COVID-19"]["recall"],
            "recall_noncovid": pc["Non-COVID"]["recall"],
            "recall_normal": pc["Normal"]["recall"],
            "normal_as_noncovid": r["normal_as_noncovid"],
            "noncovid_as_normal": r["noncovid_as_normal"],
            "checkpoint": r["checkpoint"],
        })
    if not rows:
        print("no result JSON files found, nothing to aggregate")
        return

    runs = pd.DataFrame(rows).sort_values(["model", "input_mode", "freeze_mode", "select_metric", "seed"])
    runs.to_csv(Path(out_dir) / "results_classifiers_runs.csv", index=False)

    agg_rows = []
    for keys, g in runs.groupby(
            ["model", "freeze_mode", "clahe", "train_fraction", "select_metric", "input_mode"], dropna=False):
        model, mode, clahe, frac, select_metric, input_mode = keys
        row = {"model": model, "input_mode": input_mode, "freeze_mode": mode,
               "select_metric": select_metric,
               "clahe": bool(clahe), "train_fraction": frac, "n_seeds": len(g),
               "train_images": int(g["train_images"].iloc[0]),
               "params_M": float(g["params_M"].iloc[0])}
        for col in ["accuracy", "macro_f1", "macro_auc", "infer_ms_img",
                    "f1_covid", "f1_noncovid", "f1_normal",
                    "recall_covid", "recall_noncovid", "recall_normal",
                    "normal_as_noncovid", "noncovid_as_normal"]:
            m, s = _mean_std(g[col])
            row[f"{col}_mean"] = m
            row[f"{col}_std"] = s
        # combined Normal <-> Non-COVID error count: the focus of the fine-tuning runs
        total_mean, total_std = _mean_std(g["normal_as_noncovid"] + g["noncovid_as_normal"])
        row["normal_noncovid_total_mean"] = total_mean
        row["normal_noncovid_total_std"] = total_std
        agg_rows.append(row)

    agg = pd.DataFrame(agg_rows).sort_values(["model", "input_mode", "freeze_mode", "select_metric"])
    agg.to_csv(Path(out_dir) / "results_classifiers.csv", index=False)

    print("\n================ SUMMARY (mean +/- std over seeds) ================")
    show = agg[["model", "input_mode", "freeze_mode", "select_metric", "n_seeds", "train_images", "params_M",
                "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std",
                "macro_auc_mean", "macro_auc_std", "infer_ms_img_mean"]].copy()
    show.columns = ["model", "input", "mode", "select", "seeds", "train", "params_M",
                    "acc", "acc_std", "f1", "f1_std", "auc", "auc_std", "ms/img"]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # The fine-tuning experiment is judged by the Normal <-> Non-COVID errors,
    # not by accuracy alone. Show both error directions and their sum.
    print("\n================ NORMAL <-> NON-COVID FOCUS ================")
    focus = agg[["model", "input_mode", "freeze_mode", "select_metric", "n_seeds",
                 "accuracy_mean", "macro_f1_mean",
                 "recall_noncovid_mean", "recall_normal_mean",
                 "normal_as_noncovid_mean", "noncovid_as_normal_mean",
                 "normal_noncovid_total_mean"]].copy()
    focus = focus.sort_values(["model", "input_mode", "select_metric", "normal_noncovid_total_mean"])
    focus.columns = ["model", "input", "mode", "select", "seeds", "acc", "f1",
                     "recall_noncovid", "recall_normal",
                     "normal->noncovid", "noncovid->normal", "total"]
    print(focus.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    for (model, select_metric, input_mode), g in agg.groupby(["model", "select_metric", "input_mode"]):
        g = g.sort_values("normal_noncovid_total_mean")
        best = g.iloc[0]
        print(f"\n{model} [{select_metric}, input {input_mode}]: lowest Normal<->Non-COVID error count -> "
              f"{best.freeze_mode} ({best.normal_noncovid_total_mean:.1f} errors, "
              f"acc {best.accuracy_mean:.4f})")
        base = g[g.freeze_mode == "none"]
        if len(base) and best.freeze_mode != "none":
            delta = best.normal_noncovid_total_mean - base.iloc[0].normal_noncovid_total_mean
            print(f"  change vs full fine-tuning: {delta:+.1f} errors")
    print(f"\nsaved {Path(out_dir) / 'results_classifiers.csv'}")


# ------------------------------------------------------------- main
def main():
    global CXRDataset, dev
    OUT.mkdir(parents=True, exist_ok=True)
    print("outputs  :", OUT.resolve())

    # Rebuild the summary table from JSON files already in OUT (no training).
    if os.environ.get("AGGREGATE_ONLY", "0") == "1":
        aggregate_results(OUT)
        return

    bad_modes = [m for m in FREEZE_MODES if m not in {"none", "head", "gradual"}]
    if bad_modes:
        raise ValueError(f"FREEZE_MODES must be none/head/gradual, got {bad_modes!r}")
    if SELECT_METRIC not in {"accuracy", "macro_f1", "normal_noncovid"}:
        raise ValueError("SELECT_METRIC must be accuracy, macro_f1 or normal_noncovid, "
                         f"got {SELECT_METRIC!r}")

    if INPUT_MODE not in {"full", "lung_masked", "lung_crop"}:
        raise ValueError(f"INPUT_MODE must be full, lung_masked or lung_crop, got {INPUT_MODE!r}")

    if SMOKE:
        manifest, root = make_fake_data()
        layout = "local"
        print(f"SMOKE test | fake data {root} | outputs {OUT}")
    else:
        code_dir = find_file("dataset.py")
        sys.path.insert(0, code_dir)
        manifest = os.path.join(find_file("manifest_clean.csv"), "manifest_clean.csv")
        root = find_dataset_root()
        layout = "kaggle"
        print("code dir :", code_dir)
        print("manifest :", manifest)
        print("data root:", root)

    from dataset import CLASSES as _CLASSES, CXRDataset as _CXRDataset
    global CLASSES
    CLASSES = _CLASSES
    CXRDataset = _CXRDataset

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device   :", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(CPU)")
    if dev.type != "cuda" and not SMOKE:
        print("WARNING: no GPU found. Training will be very slow.")

    print(f"models   : {MODELS}")
    print(f"seeds    : {SEEDS}")
    print(f"modes    : {FREEZE_MODES} | select {SELECT_METRIC} | epochs {EPOCHS} | lr {LR} | img {IMG}")
    print(f"input    : {INPUT_MODE}")

    failures = []
    for freeze_mode in FREEZE_MODES:
        for model_name in MODELS:
            for seed in SEEDS:
                try:
                    train_one(model_name, seed, freeze_mode, manifest, root, layout)
                except Exception as e:  # keep going so one bad model does not kill the session
                    failures.append((model_name, freeze_mode, seed, repr(e)))
                    print(f"RUN FAILED: {model_name} {freeze_mode} seed {seed}: {e}")
                    traceback.print_exc()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

    aggregate_results(OUT)
    if failures:
        print("\nFAILED RUNS:")
        for f in failures:
            print(" ", f)


if __name__ == "__main__":
    main()
