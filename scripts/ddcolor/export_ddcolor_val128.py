#!/usr/bin/env python3
"""Export matched COCO validation RGB predictions for DDColor-L baseline and best decoder.

Runs in the same folder as train_ddcolor_coco_v2.py, imports its preprocessing and
model factory, and never touches any training checkpoints or reserved test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from train_ddcolor_coco_v2 import load_pair, make_model, render_lab


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_rgb(image, path: Path) -> None:
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f'Unexpected rendered RGB data at {path}: {image.shape}/{image.dtype}')
    Image.fromarray(image, 'RGB').save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--ddcolor-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--size', type=int, default=256)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error('Requires a Slurm GPU node; do not run on the login node')
    if args.size != 256:
        ap.error('This export must match the trained 256x256 pilot')
    torch.set_num_threads(2)
    data = args.data_root.resolve()
    root = args.ddcolor_root.resolve()
    out = args.out.resolve()
    run = root / 'outputs/coco50k-v2-check-256-b2'
    config_path = run / 'run_config.json'
    id_path = run / 'selected_validation_ids.txt'
    preview_id_path = run / 'preview_ids.txt'
    best_path = run / 'best_decoder.pt'
    base_path = root / 'weights/ddcolor_modelscope/pytorch_model.bin'
    val_index = data / 'indices/shortside256/validation_ids.txt'
    for p in (config_path, id_path, preview_id_path, best_path, base_path, val_index):
        if not p.is_file():
            ap.error(f'Missing required file: {p}')
    if out.exists():
        ap.error(f'Output path exists, refusing to overwrite: {out}')

    cfg = json.loads(config_path.read_text())
    if cfg['size'] != args.size or cfg['bf16'] or cfg['val_count'] != 128:
        ap.error('Training configuration differs from expected 256px/FP32/128-image evaluation')
    if cfg['pretrained_checkpoint_bytes'] != base_path.stat().st_size:
        ap.error('Pretrained checkpoint size disagrees with original training run')
    if sha256(val_index) != cfg['val_index_sha256']:
        ap.error('Indexed validation images differ from original training run')
    ids = [line.strip() for line in id_path.read_text().splitlines() if line.strip()]
    index_ids = [line.strip() for line in val_index.read_text().splitlines() if line.strip()]
    expected = random.Random(cfg['seed'] + 1).sample(index_ids, cfg['val_count'])
    if ids != expected or len(ids) != len(set(ids)):
        ap.error('Selection IDs do not match original deterministic 128-image validation subset')
    preview_ids = [line.strip() for line in preview_id_path.read_text().splitlines() if line.strip()]
    if len(preview_ids) != 8 or len(set(preview_ids)) != 8 or not set(preview_ids).issubset(ids):
        ap.error('Original preview IDs must be eight distinct validation samples')
    paths = [data / 'data/validation' / (i + '.jpg') for i in ids]
    if not all(p.is_file() for p in paths):
        ap.error('One or more selected validation images are missing')

    device = torch.device('cuda')
    model = make_model(args.size, base_path, device)
    model.eval()
    ckpt = torch.load(best_path, map_location='cpu', weights_only=True)
    if not isinstance(ckpt, dict) or 'decoder_state_dict' not in ckpt:
        ap.error('best_decoder.pt lacks the expected decoder_state_dict')
    decoder_keys = ckpt['decoder_state_dict']
    expected_decoder_keys = {k for k in model.state_dict() if not k.startswith('encoder.')}
    if set(decoder_keys) != expected_decoder_keys:
        ap.error('Fine-tuned decoder keys differ from the expected DDColor-L architecture')
    if ckpt.get('config') != cfg:
        ap.error('Fine-tuned checkpoint configuration differs from training run')
    if not 1 <= ckpt['step'] <= 600:
        ap.error('Unexpected fine-tuned checkpoint step')
    best_step, best_val_l1 = int(ckpt['step']), float(ckpt['val_l1'])

    for subdir in ('reference', 'grayscale', 'pretrained', 'finetuned'):
        (out / subdir).mkdir(parents=True, exist_ok=False)
    print(f'DDColor-L strict pretrained load succeeded; exporting {len(paths)} matched 256px images', flush=True)
    print(f'Fine-tuned checkpoint selected at step {ckpt["step"]}, val LAB L1 {ckpt.get("val_l1")}', flush=True)
    started = time.monotonic()

    # The original pass saves exact resized reference and the neutral-L RGB input.
    original_samples = {}
    with torch.inference_mode():
        for i, path in enumerate(paths):
            x, _, L, ref_rgb = load_pair(path, args.size)
            save_rgb(ref_rgb, out / 'reference' / (path.stem + '.png'))
            neutral = np.uint8(np.rint(np.clip(x.permute(1, 2, 0).numpy(), 0, 1) * 255))
            save_rgb(neutral, out / 'grayscale' / (path.stem + '.png'))
            pred_ab = model(x.unsqueeze(0).to(device))[0].float().cpu().numpy()
            original_rgb = render_lab(L, pred_ab)
            save_rgb(original_rgb, out / 'pretrained' / (path.stem + '.png'))
            if path.stem in preview_ids:
                original_samples[path.stem] = (neutral.copy(), ref_rgb.copy(), original_rgb.copy())
            if (i + 1) % 16 == 0:
                print('Original:', i + 1, '/', len(paths), flush=True)

    # Strictly swap only the decoder/refinement weights onto the SAME pretrained encoder.
    load_info = model.load_state_dict(decoder_keys, strict=False)
    if load_info.unexpected_keys or set(load_info.missing_keys) != {
        k for k in model.state_dict() if k.startswith('encoder.')
    }:
        raise RuntimeError('Fine-tuned decoder overlay failed state-key checks')
    del ckpt
    model.eval()
    fine_samples = {}
    with torch.inference_mode():
        for i, path in enumerate(paths):
            x, _, L, _ = load_pair(path, args.size)
            pred_ab = model(x.unsqueeze(0).to(device))[0].float().cpu().numpy()
            final_rgb = render_lab(L, pred_ab)
            save_rgb(final_rgb, out / 'finetuned' / (path.stem + '.png'))
            if path.stem in preview_ids:
                fine_samples[path.stem] = final_rgb.copy()
            if (i + 1) % 16 == 0:
                print('Fine-tuned:', i + 1, '/', len(paths), flush=True)

    # Eight reproducible examples from the training run's original fixed preview list.
    label_h = 26
    canvas = Image.new('RGB', (args.size * 4, (args.size + label_h) * 8 + label_h), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, name in enumerate(('Grayscale', 'Ground truth', 'Pretrained', 'Fine-tuned')):
        draw.text((col * args.size + 4, 5), name, fill='black')
    for row, image_id in enumerate(preview_ids):
        y0 = label_h + row * (args.size + label_h)
        draw.text((4, y0 + 5), f'COCO val2017/{image_id}.jpg', fill='black')
        tiles = (*original_samples[image_id], fine_samples[image_id])
        for col, tile in enumerate(tiles):
            canvas.paste(Image.fromarray(tile), (col * args.size, y0 + label_h))
    canvas.save(out / 'fixed_eight_preview.png')

    meta = {
        'dataset': 'COCO val2017; same 128 images used for checkpoint selection; NOT final independent test',
        'sample_count': len(ids), 'image_size': args.size,
        'dataset_val_index_sha256': sha256(val_index),
        'selection_ids_sha256': sha256(id_path),
        'pretrained_checkpoint_sha256': sha256(base_path),
        'best_decoder_sha256': sha256(best_path),
        'prediction_conversion': 'OpenCV float BGR -> CIELAB; neutral-L input; model predicts LAB ab; L+ab -> clipped RGB uint8',
        'dtype': 'RGB uint8 PNG',
        'ids': ids, 'preview_ids': preview_ids,
        'time_seconds': round(time.monotonic() - started, 2),
    }
    meta['best_decoder_step'] = best_step
    meta['best_validation_lab_l1'] = best_val_l1
    (out / 'evaluation_manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('DONE:', out, '|', len(ids), 'paired images', flush=True)
    print('This output is a VALIDATION comparison, not a held-out TEST result.', flush=True)


if __name__ == '__main__':
    main()
