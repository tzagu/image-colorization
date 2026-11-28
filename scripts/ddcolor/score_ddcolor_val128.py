#!/usr/bin/env python3
"""Compute matched RGB PSNR, channelwise RGB SSIM and LPIPS AlexNet from exported PNGs.

Run on Ubuntu where the project's CPU lpips, torch, scikit-image and Pillow already work.
The evaluation uses the same 128 validation examples selected during fine-tuning.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        if im.mode != 'RGB' or im.size != (256, 256):
            raise ValueError(f'Expected RGB 256x256 PNG at {path}, found {im.mode} {im.size}')
        return np.asarray(im, dtype=np.uint8).copy()


def metrics(ref, pred):
    a = ref.astype(np.float32) / 255.0
    b = pred.astype(np.float32) / 255.0
    psnr = float(peak_signal_noise_ratio(a, b, data_range=1.0))
    ssim = float(structural_similarity(a, b, channel_axis=2, data_range=1.0))
    return psnr, ssim


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    return {'mean': round(float(a.mean()), 6), 'std_sample': round(float(a.std(ddof=1)), 6),
            'min': round(float(a.min()), 6), 'max': round(float(a.max()), 6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    root = args.images.resolve()
    output = args.output.resolve()
    meta = json.loads((root / 'evaluation_manifest.json').read_text())
    ids = meta['ids']
    if meta['sample_count'] != len(ids) or len(ids) != len(set(ids)) or len(ids) != 128:
        ap.error('Expected 128 unique matched validation image IDs')
    if 'NOT final independent test' not in meta['dataset']:
        ap.error('Unexpected evaluation provenance: expected validation dataset')
    if output.exists():
        ap.error(f'Output directory already exists, refusing overwrite: {output}')

    # LPIPS weights and AlexNet cache must be available locally. Fail, never substitute a surrogate.
    try:
        import torch
        import lpips
    except ImportError as exc:
        ap.error(f'Requires torch and lpips in your Ubuntu Python environment: {exc}')
    torch.set_num_threads(2)
    metric = lpips.LPIPS(net='alex').to('cpu').eval()
    names = ['grayscale', 'pretrained', 'finetuned']
    rows = []
    with torch.inference_mode():
        for idx, image_id in enumerate(ids):
            filename = image_id + '.png'
            ref = load_rgb(root / 'reference' / filename)
            ref_tensor = torch.from_numpy(ref.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
            for name in names:
                pred = load_rgb(root / name / filename)
                p, s = metrics(ref, pred)
                pred_tensor = torch.from_numpy(pred.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
                perceptual = float(metric(ref_tensor, pred_tensor).item())
                rows.append({'image_id': image_id, 'model': name,
                             'psnr_db': p, 'rgb_ssim': s, 'lpips_alex': perceptual})
            if (idx + 1) % 16 == 0:
                print(f'Computed {idx + 1}/{len(ids)} images', flush=True)

    output.mkdir(parents=True, exist_ok=False)
    cols = ['image_id', 'model', 'psnr_db', 'rgb_ssim', 'lpips_alex']
    with (output / 'metrics_per_image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    agg = {}
    for model in names:
        subset = [r for r in rows if r['model'] == model]
        agg[model] = {k: summarize([r[k] for r in subset]) for k in ('psnr_db', 'rgb_ssim', 'lpips_alex')}
    summary = {
        'dataset': 'COCO val2017: 128 images used for v2 checkpoint selection; NOT independent test',
        'n_images': len(ids), 'size': 256, 'input_rgb': 'PNG uint8',
        'psnr': 'skimage peak_signal_noise_ratio on RGB floats [0,1], data_range=1',
        'ssim': 'skimage structural_similarity on RGB floats [0,1], channel_axis=2, data_range=1',
        'lpips': 'lpips.LPIPS(net=alex), RGB tensors scaled to [-1,1], CPU',
        'model_provenance': {
            'pretrained_ddcolor_sha256': meta['pretrained_checkpoint_sha256'],
            'finetuned_decoder_sha256': meta['best_decoder_sha256'],
            'finetuned_decoder_step': meta['best_decoder_step'],
        },
        'results': agg,
    }
    (output / 'metrics_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (output / 'metrics_summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'n', 'psnr_mean_db', 'psnr_std', 'rgb_ssim_mean', 'rgb_ssim_std', 'lpips_alex_mean', 'lpips_alex_std'])
        for name in names:
            a = agg[name]
            writer.writerow([name, len(ids), a['psnr_db']['mean'], a['psnr_db']['std_sample'],
                             a['rgb_ssim']['mean'], a['rgb_ssim']['std_sample'],
                             a['lpips_alex']['mean'], a['lpips_alex']['std_sample']])
    print('\nMATCHED VALIDATION METRICS (NOT A FINAL TEST):')
    for name in names:
        a = agg[name]
        print(f'{name:12s}: PSNR={a["psnr_db"]["mean"]:.3f}dB, '
              f'RGB SSIM={a["rgb_ssim"]["mean"]:.4f}, LPIPS-Alex={a["lpips_alex"]["mean"]:.4f}')
    print('Results:', output)


if __name__ == '__main__':
    main()
