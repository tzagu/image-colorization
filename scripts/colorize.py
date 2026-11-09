#!/usr/bin/env python3
"""Colourize one image or a directory using a trained CNN or GAN generator.

Run from the image-colorization repository root:
    python -m scripts.colorize --checkpoint /path/to/checkpoint.pt \
        --input /path/to/gray.jpg --output /path/to/predictions

The checkpoint must come from this project's trusted training code.
Output matches the model's training crop/resize preprocessing; it is not
full-resolution colourization. No source image or prediction is uploaded.
"""

import argparse
from pathlib import Path

import numpy as np

import torch
from PIL import Image

from src.data.preprocess import lab_to_rgb, load_lab_pair
from src.models.cnn import ColorizationCNN

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Trusted CNN checkpoint.pt, GAN checkpoint.pt, or GAN best_generator.pt")
    parser.add_argument("--input", type=Path, required=True,
                        help="A grayscale photograph or a folder of images")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory (kept separate from source images)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--image-size", type=int, default=None,
                        help="Override image size if missing from checkpoint config")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.input.exists():
        parser.error(f"Input not found: {args.input}")

    files = ([args.input] if args.input.is_file() else sorted(
        p for p in args.input.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_SUFFIXES
    ))
    if not files:
        parser.error("No image files found in input")
    if any(p.suffix.lower() not in VALID_SUFFIXES for p in files):
        parser.error("Input must be a supported image format")

    # weights_only avoids executing arbitrary Python objects from a checkpoint.
    # Even so, only load checkpoints produced by our trusted training pipeline.
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        parser.error("Unexpected checkpoint layout (expected a dict)")
    weights = ckpt.get("model_state_dict")
    model_type = "CNN"
    if weights is None:
        weights = ckpt.get("generator_state_dict")
        model_type = "GAN generator"
    if weights is None:
        parser.error("No model_state_dict or generator_state_dict in checkpoint")

    settings = ckpt.get("config") or {}
    size = args.image_size or int(settings.get("image_size", 128))
    if size < 32 or size % 4:
        parser.error("Image size must be >=32 and divisible by 4")
    model = ColorizationCNN().to(args.device)
    model.load_state_dict(weights, strict=True)
    model.eval()

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {model_type}; size={size}x{size}; device={args.device}", flush=True)
    for idx, path in enumerate(files, start=1):
        L, _ = load_lab_pair(path, image_size=size)
        lightness = torch.from_numpy(L).unsqueeze(0).float().to(args.device)
        with torch.inference_mode():
            ab = model(lightness)[0].cpu().numpy()
        result = lab_to_rgb(L, ab)
        target = args.output / f"{path.stem}_colorized.png"
        Image.fromarray(result).save(target)
        grayscale = lab_to_rgb(L, np.zeros_like(ab))
        comparison = Image.new("RGB", (2 * size, size))
        comparison.paste(Image.fromarray(grayscale), (0, 0))
        comparison.paste(Image.fromarray(result), (size, 0))
        comparison_target = args.output / f"{path.stem}_comparison.png"
        comparison.save(comparison_target)
        print(f"[{idx}/{len(files)}] {target} | {comparison_target}", flush=True)


if __name__ == "__main__":
    main()
