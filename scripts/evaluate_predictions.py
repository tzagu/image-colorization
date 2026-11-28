#!/usr/bin/env python3
"""Evaluate saved colourization PNGs against source RGB images.

Run from project repository root with ``python -m scripts.evaluate_predictions``.
Requires Pillow, numpy, scikit-image and the project's ``src.data.preprocess``.
Optionally requires torch and lpips for --lpips.

Images are compared after the *same LAB preprocessing and 128x128 crop* used
by the training/inference pipeline, not against arbitrary original dimensions.

Usage:
    python -m scripts.evaluate_predictions \
      --input-dir "$HOME/cv-dataset-check/pilot002/validation" \
      --prediction-dir "$HOME/cv-dataset-check/coco-final-cnn-test" \
      --output "$HOME/cv-dataset-check/coco-cnn-eval" --image-size 128
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.data.preprocess import lab_to_rgb, load_lab_pair


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True, help='Source color JPG/PNG images')
    parser.add_argument('--prediction-dir', type=Path, required=True, help='Images named <stem>_colorized.png')
    parser.add_argument('--output', type=Path, required=True, help='Output directory for metrics.csv and summary.json')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--lpips', action='store_true', help='Calculate LPIPS using pretrained AlexNet (requires lpips and torch)')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'], help='Only used for LPIPS')
    return parser.parse_args()


def build_lpips(device):
    try:
        import torch
        import lpips
    except ImportError as exc:
        raise SystemExit('LPIPS requested but not installed. On your laptop, run: python -m pip install lpips') from exc
    network = lpips.LPIPS(net='alex').to(device).eval()
    return torch, network


def as_lpips_tensor(torch, image, device):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).float().to(device) * 2.0 - 1.0


def main():
    args = parse_args()
    if args.image_size < 16:
        raise SystemExit('--image-size must be >=16')
    source = args.input_dir.expanduser().resolve()
    predicted = args.prediction_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir() or not predicted.is_dir():
        raise SystemExit(f'Input and prediction directories must exist: {source}, {predicted}')

    images = sorted(x for x in source.iterdir() if x.is_file() and x.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not images:
        raise SystemExit(f'No source images in {source}')
    output.mkdir(parents=True, exist_ok=True)

    torch, network = build_lpips(args.device) if args.lpips else (None, None)
    rows = []
    missing = []
    for i, path in enumerate(images, 1):
        target = predicted / f'{path.stem}_colorized.png'
        if not target.exists():
            missing.append(path.name)
            continue
        try:
            L, ab = load_lab_pair(path, image_size=args.image_size)
            original = np.asarray(lab_to_rgb(L, ab), dtype=np.uint8)
            with Image.open(target) as img:
                pred = np.asarray(img.convert('RGB'), dtype=np.uint8)
        except Exception as exc:
            raise RuntimeError(f'Failed reading {path.name} / {target.name}: {exc}') from exc
        if original.shape != pred.shape or original.shape != (args.image_size, args.image_size, 3):
            raise RuntimeError(f'Image size mismatch: {path.name}: original {original.shape}, predicted {pred.shape}')
        truth_float = original.astype(np.float32) / 255.0
        pred_float = pred.astype(np.float32) / 255.0
        psnr = float(peak_signal_noise_ratio(truth_float, pred_float, data_range=1.0))
        ssim = float(structural_similarity(truth_float, pred_float, data_range=1.0, channel_axis=-1))
        row = {'filename': path.name, 'psnr_db': psnr, 'ssim_rgb': ssim}
        if network is not None:
            with torch.inference_mode():
                score = network(as_lpips_tensor(torch, truth_float, args.device), as_lpips_tensor(torch, pred_float, args.device))
            row['lpips_alex'] = float(score.item())
        rows.append(row)
        if i % 100 == 0:
            print(f'Evaluated {i}/{len(images)} source images', flush=True)

    if missing:
        raise SystemExit(
            f'Missing {len(missing)}/{len(images)} predictions; no partial metrics written. '
            f'Examples: {missing[:5]}'
        )
    if not rows:
        raise SystemExit('No valid image pairs evaluated')

    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fields = [key for key in rows[0] if key != 'filename']
    summary = {
        'n_images': len(rows),
        'reference': str(source),
        'predictions': str(predicted),
        'preprocessing': f'project LAB transform at {args.image_size}x{args.image_size}',
        'metrics': {key: {
            'mean': float(np.mean([r[key] for r in rows])),
            'std': float(np.std([r[key] for r in rows])),
        } for key in fields},
        'note': 'Only a baseline diagnostic unless the source images are a confirmed evaluation holdout. '
                'Do not compare metrics across datasets as if they used a common test set.'
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    print('Saved:', output / 'metrics.csv', 'and', output / 'summary.json')


if __name__ == '__main__':
    main()
