"""Inference helpers for the ExplainCXR web app.

Loads the trained timm checkpoints and predicts Normal / Bacterial / Viral.
The exploratory Grad-CAM and pseudo-lung-mask helpers are kept for the
separate XAI command-line workflow; the app uses :func:`predict`.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

CLASSES = ["Normal", "Bacterial", "Viral"]          # same order as training
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG = 224
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Test-set numbers (mean over 3 seeds) from the paper's Table 1.
MODEL_INFO = {
    "convnextv2_tiny": dict(
        label="ConvNeXtV2-Tiny (Recommended)", timm="convnextv2_tiny",
        best_seed=123, macro_f1=0.831, accuracy=0.834, auc=0.932,
        note="Best overall accuracy."),
    "maxvit_tiny_tf_224": dict(
        label="MaxViT-Tiny", timm="maxvit_tiny_tf_224",
        best_seed=2024, macro_f1=0.831, accuracy=0.828, auc=0.926,
        note="Almost the same accuracy as ConvNeXtV2-Tiny, a bit slower."),
    "deit3_small_patch16_224": dict(
        label="DeiT III-Small", timm="deit3_small_patch16_224",
        best_seed=2024, macro_f1=0.821, accuracy=0.817, auc=0.928,
        note="Good middle option."),
    "mobilenetv4_conv_small": dict(
        label="MobileNetV4-Conv-Small", timm="mobilenetv4_conv_small",
        best_seed=42, macro_f1=0.775, accuracy=0.789, auc=0.897,
        note="Fastest and smallest, but less accurate."),
}
DEFAULT_MODEL = "convnextv2_tiny"

_tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_checkpoint(key: str) -> Path | None:
    """Look in models/ for the checkpoint saved by train_classifier.py."""
    seed = MODEL_INFO[key]["best_seed"]
    preferred = MODELS_DIR / f"best_{key}_seed{seed}_frac1.0_none_selmacro_f1.pt"
    if preferred.is_file():
        return preferred
    for pattern in (f"best_{key}_seed*.pt", f"*{key}*.pt"):
        found = sorted(MODELS_DIR.glob(pattern))
        if found:
            return found[0]
    return None


def available_models() -> list[str]:
    return [k for k in MODEL_INFO if find_checkpoint(k) is not None]


def load_model(key: str):
    ckpt = find_checkpoint(key)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint for {key} in {MODELS_DIR}")
    model = timm.create_model(MODEL_INFO[key]["timm"], pretrained=False,
                              num_classes=len(CLASSES))
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def preprocess(pil: Image.Image):
    """Same steps as training: gray -> 3 channels -> 224x224 -> ImageNet norm."""
    gray = pil.convert("L")
    rgb = gray.convert("RGB")
    x = _tf(rgb).unsqueeze(0).to(DEVICE)
    gray224 = np.array(gray.resize((IMG, IMG), Image.BILINEAR))
    return x, gray224


def predict(pil: Image.Image, key: str, model=None) -> dict:
    """Run classification only (no Grad-CAM or lung mask)."""
    model = model or load_model(key)
    x, gray224 = preprocess(pil)

    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000

    return dict(probs=probs, pred=int(probs.argmax()), gray=gray224, ms=ms)


def _target_layer_and_reshape(key: str, model):
    if key == "convnextv2_tiny":
        return model.stages[-1], None
    if key == "maxvit_tiny_tf_224":
        return model.stages[-1], None
    if key == "mobilenetv4_conv_small":
        return model.blocks[-1], None
    if key == "deit3_small_patch16_224":
        def reshape(t):                     # (B, 1+196, C) -> (B, C, 14, 14)
            t = t[:, 1:, :]
            s = int(t.shape[1] ** 0.5)
            return t.reshape(t.size(0), s, s, t.size(2)).permute(0, 3, 1, 2)
        return model.blocks[-1].norm1, reshape
    raise ValueError(key)


def pseudo_lung_mask(gray: np.ndarray) -> np.ndarray:
    """CLAHE + Otsu + largest contours. Approximate, NOT an expert mask."""
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = gray.shape[0] * gray.shape[1]
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    keep = [c for c in cnts[:2] if 0.03 * area < cv2.contourArea(c) < 0.6 * area]
    if not keep and cnts:
        keep = cnts[:1]
    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(mask, keep, -1, 1, thickness=cv2.FILLED)
    return mask


def inside_lung_energy(cam: np.ndarray, mask: np.ndarray) -> float:
    h = np.maximum(cam, 0)
    total = h.sum()
    return float((h * mask).sum() / total) if total > 0 else float("nan")


def analyze(pil: Image.Image, key: str, model=None) -> dict:
    """Run prediction + Grad-CAM + lung mask for one image."""
    model = model or load_model(key)
    x, gray224 = preprocess(pil)

    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000

    pred = int(probs.argmax())
    layer, reshape = _target_layer_and_reshape(key, model)
    with GradCAM(model=model, target_layers=[layer], reshape_transform=reshape) as cam_fn:
        cam = cam_fn(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    mask = pseudo_lung_mask(gray224)
    return dict(probs=probs, pred=pred, cam=cam, mask=mask, gray=gray224,
                e_in=inside_lung_energy(cam, mask), ms=ms)


# ---------------------------------------------------------------- images
def gray_rgb(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def heatmap_overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * gray_rgb(gray) + alpha * heat)


def mask_overlay(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    base = gray_rgb(gray).astype(np.float32)
    green = np.zeros_like(base)
    green[..., 1] = 200
    out = np.where(mask[..., None] > 0, 0.6 * base + 0.4 * green, base)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.uint8(out)
    cv2.drawContours(out, cnts, -1, (45, 212, 191), 2)
    return out