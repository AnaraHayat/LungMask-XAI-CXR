"""Explainable inference for the three-class chest X-ray classifier.

This module loads one of the trained timm checkpoints, predicts
Normal / Bacterial / Viral, and produces a Grad-CAM overlay plus a
pseudo-lung mask and inside-lung energy fraction.

The pseudo-mask is generated with CLAHE + Otsu thresholding + largest
contour. It is NOT a ground-truth lung annotation. Treat the explanation
as exploratory and research-only.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

CLASSES = ["Normal", "Bacterial", "Viral"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

ARCHITECTURES = {
    "convnextv2_tiny": "convnextv2_tiny",
    "maxvit_tiny_tf_224": "maxvit_tiny_tf_224",
    "deit3_small_patch16_224": "deit3_small_patch16_224",
    "mobilenetv4_conv_small": "mobilenetv4_conv_small",
    "resnet50": "resnet50",
    "densenet201": "densenet201",
    "mobilenetv2_100": "mobilenetv2_100",
}


@dataclass
class Explanation:
    predicted_class: str
    predicted_index: int
    explained_class: str
    confidence: float
    probabilities: dict[str, float]
    original_rgb: np.ndarray
    cam: np.ndarray
    overlay: np.ndarray
    mask: np.ndarray
    e_in: float


def find_checkpoints(root: str | Path = ".") -> list[Path]:
    """Find common PyTorch checkpoint files without scanning huge data folders."""
    root = Path(root).resolve()
    skip_dirs = {
        ".git",
        "venv",
        ".venv",
        "__pycache__",
        ".ipynb_checkpoints",
        "node_modules",
        "data",
    }
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for filename in filenames:
            if Path(filename).suffix.lower() in {".pt", ".pth", ".ckpt"}:
                found.append(Path(dirpath) / filename)
    return sorted(found, key=lambda p: str(p).lower())


def infer_architecture(checkpoint_path: str | Path) -> str:
    name = Path(checkpoint_path).name.lower()
    if "convnextv2" in name:
        return "convnextv2_tiny"
    if "maxvit" in name:
        return "maxvit_tiny_tf_224"
    if "deit3" in name:
        return "deit3_small_patch16_224"
    if "mobilenetv4" in name:
        return "mobilenetv4_conv_small"
    if "densenet201" in name:
        return "densenet201"
    if "resnet50" in name:
        return "resnet50"
    if "mobilenetv2" in name:
        return "mobilenetv2_100"
    raise ValueError(
        "Could not infer the model architecture from the checkpoint name. "
        "Pass an architecture explicitly, for example --architecture convnextv2_tiny."
    )


def load_state_dict(checkpoint_path: str | Path, device: torch.device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict):
        state = None
        for key in ("model", "state_dict", "model_state", "model_state_dict"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                state = candidate
                break
        if state is None:
            state = checkpoint
    elif hasattr(checkpoint, "state_dict"):
        state = checkpoint.state_dict()
    else:
        state = checkpoint

    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a state dictionary.")

    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    if state and all(k.startswith("model.") for k in state):
        state = {k[len("model.") :]: v for k, v in state.items()}
    return state


def get_target_layer(model: torch.nn.Module):
    """Return the last spatial layer used for Grad-CAM."""
    stages = getattr(model, "stages", None)
    if stages is not None and len(stages) > 0:
        last = stages[-1]
        blocks = getattr(last, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            return blocks[-1]
        return last

    blocks = getattr(model, "blocks", None)
    if blocks is not None and len(blocks) > 0:
        last = blocks[-1]
        if hasattr(last, "norm1"):
            return last.norm1
        return last

    features = getattr(model, "features", None)
    if features is not None and len(features) > 0:
        return features[-1]

    if hasattr(model, "layer4"):
        return model.layer4[-1]

    raise ValueError("Could not determine a Grad-CAM target layer for this model.")


def _to_4d(activations: torch.Tensor) -> torch.Tensor:
    """Convert CNN [B,C,H,W] or ViT [B,N,C] activations to [B,C,H,W]."""
    if activations.ndim == 4:
        return activations
    if activations.ndim != 3:
        raise ValueError(f"Unsupported activation shape: {tuple(activations.shape)}")

    batch, tokens, channels = activations.shape
    if tokens > 1:
        grid = int(round((tokens - 1) ** 0.5))
        if grid * grid == tokens - 1:
            tokens = activations[:, 1:, :]
            return tokens.reshape(batch, grid, grid, channels).permute(0, 3, 1, 2)

    grid = int(round(tokens ** 0.5))
    if grid * grid != tokens:
        raise ValueError(f"Cannot reshape {tokens} tokens into a square grid.")
    return activations.reshape(batch, grid, grid, channels).permute(0, 3, 1, 2)


def gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    target_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute Grad-CAM for one image. Returns cam, probabilities, predicted index."""
    activations: torch.Tensor | None = None

    def forward_hook(_module, _inputs, output):
        nonlocal activations
        if isinstance(output, (tuple, list)):
            output = output[0]
        activations = output

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        predicted_index = int(torch.argmax(logits, dim=1).item())

        if activations is None:
            raise RuntimeError("The Grad-CAM forward hook did not receive activations.")

        explain_index = predicted_index if target_class is None else int(target_class)
        score = logits[0, explain_index]
        gradients = torch.autograd.grad(score, activations, retain_graph=False, create_graph=False)[0]

        act_4d = _to_4d(activations)
        grad_4d = _to_4d(gradients)
        weights = grad_4d.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act_4d).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam -= cam.min()
        cam /= cam.max() + 1e-8
        return cam.astype(np.float32), probabilities, predicted_index
    finally:
        handle.remove()


def preprocess_image(
    image: Image.Image,
    img_size: int = 224,
    use_clahe: bool = False,
) -> tuple[torch.Tensor, np.ndarray]:
    """Apply the same grayscale / CLAHE / ImageNet preprocessing used for training."""
    gray = np.array(image.convert("L"))
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    rgb = Image.fromarray(gray).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    tensor = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )(rgb)
    return tensor.unsqueeze(0), np.array(rgb)


def pseudo_lung_mask(image: Image.Image, size: int = 224) -> np.ndarray:
    """Generate a pseudo-lung mask with CLAHE + Otsu + largest contour."""
    gray = np.array(image.convert("L").resize((size, size), Image.BILINEAR))
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros((size, size), dtype=np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return (mask.astype(np.float32) / 255.0)


def inside_lung_energy(cam: np.ndarray, mask: np.ndarray) -> float:
    positive = np.maximum(cam, 0.0)
    total = float(positive.sum())
    if total <= 0:
        return 0.0
    return float((positive * mask).sum() / total)


def make_overlay(cam: np.ndarray, rgb: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend a red/yellow Grad-CAM heatmap over the X-ray.

    Low-activation areas stay close to the original image, so the overlay reads
    as red/yellow where the model is focusing rather than as a full blue wash.
    """
    cam = np.clip(cam, 0.0, 1.0)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    base = rgb.astype(np.float32) / 255.0
    visibility = np.clip((cam - 0.15) / 0.85, 0.0, 1.0)
    weight = (visibility[..., None] * alpha).astype(np.float32)
    overlay = base * (1.0 - weight) + heatmap * weight
    return np.uint8(np.clip(overlay * 255, 0, 255))


def explanation_figure(explanation: Explanation, dpi: int = 200) -> bytes:
    """Render a three-panel explanation figure and return PNG bytes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(explanation.original_rgb)
    axes[0].set_title("Input X-ray")
    axes[0].axis("off")

    axes[1].imshow(explanation.overlay)
    axes[1].set_title(f"Grad-CAM: {explanation.explained_class}")
    axes[1].axis("off")

    axes[2].imshow(explanation.mask, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title("Pseudo-lung mask")
    axes[2].axis("off")

    fig.suptitle(
        f"Prediction: {explanation.predicted_class} "
        f"({explanation.confidence:.1%}) | E_in = {explanation.e_in:.3f}",
        y=1.02,
    )
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


class XAIExplainer:
    def __init__(
        self,
        checkpoint_path: str | Path,
        architecture: str | None = None,
        device: str = "auto",
        img_size: int = 224,
        use_clahe: bool = False,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.architecture = architecture or infer_architecture(self.checkpoint_path)
        if self.architecture not in ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture: {self.architecture}. "
                f"Choose one of: {', '.join(ARCHITECTURES)}"
            )

        self.img_size = int(img_size)
        self.use_clahe = bool(use_clahe)

        self.model = timm.create_model(
            self.architecture,
            pretrained=False,
            num_classes=len(CLASSES),
        )
        state = load_state_dict(self.checkpoint_path, self.device)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            missing_preview = ", ".join(missing[:5]) or "none"
            unexpected_preview = ", ".join(unexpected[:5]) or "none"
            raise RuntimeError(
                "Checkpoint and architecture do not match: "
                f"{len(missing)} missing and {len(unexpected)} unexpected keys. "
                f"Missing examples: {missing_preview}. "
                f"Unexpected examples: {unexpected_preview}. "
                "Select the architecture used for training."
            )
        self.model.to(self.device)
        self.model.eval()
        self.target_layer = get_target_layer(self.model)

    @torch.enable_grad()
    def explain(
        self,
        image: Image.Image,
        target_class: int | None = None,
    ) -> Explanation:
        tensor, rgb = preprocess_image(
            image,
            img_size=self.img_size,
            use_clahe=self.use_clahe,
        )
        tensor = tensor.to(self.device)

        cam, probabilities, predicted_index = gradcam(
            self.model,
            tensor,
            self.target_layer,
            target_class=target_class,
        )

        explained_index = predicted_index if target_class is None else int(target_class)
        mask = pseudo_lung_mask(image, size=self.img_size)
        e_in = inside_lung_energy(cam, mask)
        overlay = make_overlay(cam, rgb)

        return Explanation(
            predicted_class=CLASSES[predicted_index],
            predicted_index=predicted_index,
            explained_class=CLASSES[explained_index],
            confidence=float(probabilities[predicted_index]),
            probabilities={
                class_name: float(probabilities[idx])
                for idx, class_name in enumerate(CLASSES)
            },
            original_rgb=rgb,
            cam=cam,
            overlay=overlay,
            mask=mask,
            e_in=e_in,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Chest X-ray image")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained .pt checkpoint")
    parser.add_argument("--architecture", default=None, help="timm architecture name")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--img-size", default=224, type=int)
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE before inference")
    parser.add_argument(
        "--target-class",
        default=None,
        choices=[None, "Normal", "Bacterial", "Viral"],
        help="Class to explain; default is the predicted class",
    )
    parser.add_argument(
        "--out",
        default=Path("outputs/xai_single.png"),
        type=Path,
        help="Output PNG path",
    )
    args = parser.parse_args()

    target_index = None if args.target_class is None else CLASSES.index(args.target_class)
    image = Image.open(args.image).convert("RGB")
    explainer = XAIExplainer(
        checkpoint_path=args.checkpoint,
        architecture=args.architecture,
        device=args.device,
        img_size=args.img_size,
        use_clahe=args.clahe,
    )
    explanation = explainer.explain(image, target_class=target_index)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(explanation_figure(explanation))

    print(f"Prediction : {explanation.predicted_class} ({explanation.confidence:.2%})")
    print(f"Explained  : {explanation.explained_class}")
    print("Probabilities:")
    for class_name, probability in explanation.probabilities.items():
        print(f"  {class_name:9s}: {probability:.4f}")
    print(f"Inside-lung energy fraction (E_in): {explanation.e_in:.4f}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
