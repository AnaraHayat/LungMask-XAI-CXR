"""Probability-averaging ensemble for chest X-ray classification.

The paper's exploratory ensemble combines three architecture families:

* ConvNeXtV2-Tiny (CNN)
* MaxViT-Tiny (hybrid CNN-transformer)
* DeiT III-Small (transformer)

Each member returns class probabilities for Normal / Bacterial / Viral.
The ensemble averages those probabilities.  Horizontal-flip averaging can
be enabled at test time, matching the exploratory paper run.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

from src import inference as inf

ENSEMBLE_KEYS = (
    "convnextv2_tiny",
    "maxvit_tiny_tf_224",
    "deit3_small_patch16_224",
)

# Exploratory internal-test numbers reported in the paper.
ENSEMBLE_INFO = dict(
    label="Ensemble (ConvNeXtV2 + MaxViT + DeiT)",
    macro_f1=0.845,
    accuracy=0.841,
    note="Paper exploratory ensemble; score depends on the checkpoints in models/.",
)


def available_members() -> list[str]:
    """Return the ensemble members whose checkpoints are in models/."""
    return [key for key in ENSEMBLE_KEYS if inf.find_checkpoint(key) is not None]


def missing_members() -> list[str]:
    return [key for key in ENSEMBLE_KEYS if inf.find_checkpoint(key) is None]


def is_ready() -> bool:
    """True when all three ensemble checkpoints can be found."""
    return not missing_members()


def _load_state_dict(path: Path) -> dict:
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        for wrapper in ("state_dict", "model_state_dict", "model"):
            inner = state.get(wrapper)
            if isinstance(inner, dict):
                state = inner
                break
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dict")
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    return state


def load_ensemble(keys=None, checkpoint_paths=None) -> list[tuple[str, torch.nn.Module]]:
    """Load the requested ensemble members.

    Parameters
    ----------
    keys:
        Architecture keys.  Defaults to all three paper members.
    checkpoint_paths:
        Optional mapping ``{key: path}``.  When omitted, checkpoints are
        discovered in ``models/`` with :func:`src.inference.find_checkpoint`.
    """
    keys = tuple(keys) if keys is not None else ENSEMBLE_KEYS
    checkpoint_paths = checkpoint_paths or {}

    unknown = [key for key in keys if key not in inf.MODEL_INFO]
    if unknown:
        raise KeyError(f"Unknown ensemble member(s): {', '.join(unknown)}")

    loaded: list[tuple[str, torch.nn.Module]] = []
    for key in keys:
        ckpt = checkpoint_paths.get(key)
        ckpt = Path(ckpt) if ckpt is not None else inf.find_checkpoint(key)
        if ckpt is None or not ckpt.is_file():
            raise FileNotFoundError(f"No checkpoint for {key} in {inf.MODELS_DIR}")

        model = timm.create_model(
            inf.MODEL_INFO[key]["timm"],
            pretrained=False,
            num_classes=len(inf.CLASSES),
        )
        model.load_state_dict(_load_state_dict(ckpt))
        loaded.append((key, model.to(inf.DEVICE).eval()))
    return loaded


@torch.no_grad()
def predict(pil: Image.Image, models=None, tta_flip: bool = True) -> dict:
    """Predict one image with the ensemble.

    The returned probabilities are the mean of the member probabilities.
    With ``tta_flip=True`` each member also sees a horizontally flipped
    copy and its two probability vectors are averaged before the ensemble
    mean is taken.
    """
    models = models or load_ensemble()
    x, gray224 = inf.preprocess(pil)

    t0 = time.perf_counter()
    member_probs: dict[str, np.ndarray] = {}
    probs_list = []
    for key, model in models:
        probs = F.softmax(model(x), dim=1)
        if tta_flip:
            flipped = torch.flip(x, dims=[3])
            probs = 0.5 * (probs + F.softmax(model(flipped), dim=1))
        probs = probs[0].cpu().numpy()
        member_probs[key] = probs
        probs_list.append(probs)

    probs = np.mean(np.stack(probs_list, axis=0), axis=0)
    if inf.DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000

    return dict(
        probs=probs,
        pred=int(probs.argmax()),
        gray=gray224,
        ms=ms,
        member_probs=member_probs,
        members=[key for key, _ in models],
    )
