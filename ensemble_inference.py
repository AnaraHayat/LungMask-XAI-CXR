"""Command-line inference for the ConvNeXtV2 + MaxViT + DeiT ensemble.

Examples
--------
Use the checkpoints discovered in ``models/``::

    python ensemble_inference.py --image path/to/xray.jpg

Choose explicit checkpoints::

    python ensemble_inference.py --image path/to/xray.jpg \
        --checkpoint convnextv2_tiny=path/to/convnextv2.pt \
        --checkpoint maxvit_tiny_tf_224=path/to/maxvit.pt \
        --checkpoint deit3_small_patch16_224=path/to/deit.pt

Save the probabilities as JSON::

    python ensemble_inference.py --image path/to/xray.jpg --out outputs/ensemble.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src import ensemble as ens
from src.inference import CLASSES


def _checkpoint(spec: str) -> tuple[str, Path]:
    key, separator, path = spec.partition("=")
    if not separator or not key or not path:
        raise argparse.ArgumentTypeError("use KEY=PATH")
    if key not in ens.ENSEMBLE_KEYS:
        raise argparse.ArgumentTypeError(
            f"KEY must be one of: {', '.join(ens.ENSEMBLE_KEYS)}"
        )
    return key, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--image", required=True, type=Path, help="chest X-ray image")
    parser.add_argument(
        "--members",
        default=",".join(ens.ENSEMBLE_KEYS),
        help="comma-separated member keys (default: all three)",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        type=_checkpoint,
        metavar="KEY=PATH",
        help="override a member checkpoint; repeat for each member",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="disable horizontal-flip averaging at test time",
    )
    parser.add_argument("--out", type=Path, help="optional JSON output path")
    args = parser.parse_args()

    members = tuple(item.strip() for item in args.members.split(",") if item.strip())
    unknown = [key for key in members if key not in ens.ENSEMBLE_KEYS]
    if unknown:
        parser.error(f"unknown member(s): {', '.join(unknown)}")

    checkpoints = dict(args.checkpoint)
    models = ens.load_ensemble(keys=members, checkpoint_paths=checkpoints)
    result = ens.predict(Image.open(args.image), models=models, tta_flip=not args.no_tta)

    print(
        f"Ensemble prediction: {CLASSES[result['pred']]} "
        f"({result['probs'][result['pred']] * 100:.1f}%)"
    )
    for class_name, probability in zip(CLASSES, result["probs"]):
        print(f"  {class_name:9s} {probability * 100:6.2f}%")
    print("Member probabilities:")
    for key, probabilities in result["member_probs"].items():
        summary = ", ".join(
            f"{class_name} {probability * 100:.1f}%"
            for class_name, probability in zip(CLASSES, probabilities)
        )
        print(f"  {key:26s} {summary}")
    print(f"Inference time: {result['ms']:.0f} ms")

    if args.out:
        payload = {
            "image": str(args.image),
            "predicted_class": CLASSES[result["pred"]],
            "predicted_index": result["pred"],
            "probabilities": {
                class_name: float(probability)
                for class_name, probability in zip(CLASSES, result["probs"])
            },
            "members": result["members"],
            "member_probabilities": {
                key: {
                    class_name: float(probability)
                    for class_name, probability in zip(CLASSES, probabilities)
                }
                for key, probabilities in result["member_probs"].items()
            },
            "tta_flip": not args.no_tta,
            "inference_ms": result["ms"],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
