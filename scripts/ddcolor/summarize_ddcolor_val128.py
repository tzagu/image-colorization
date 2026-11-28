#!/usr/bin/env python3
"""Safely summarize matched COCO validation metrics, including exact-match PSNR.

Why: mean(per-image PSNR) can be +inf if a reference equals a prediction.
For equal-size RGB images with identical skimage PSNR conventions, convert
PSNR dB back to image MSE, average those MSEs, then convert to dB.

This reuses existing metrics_per_image.csv; does not reload images/models/LPIPS.
"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

METRICS = ("psnr_db", "rgb_ssim", "lpips_alex")
MODELS = ("grayscale", "pretrained", "finetuned")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path,
                   help="existing metrics_per_image.csv")
    p.add_argument("--output", required=True, type=Path,
                   help="new corrected presentation CSV (refuses overwrite)")
    args = p.parse_args()
    if not args.input.is_file():
        p.error(f"Input does not exist: {args.input}")
    if args.output.exists():
        p.error(f"Will not overwrite existing file: {args.output}")

    by_model = {name: {} for name in MODELS}
    with args.input.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(("image_id", "model", *METRICS)).issubset(reader.fieldnames or []):
            p.error("CSV missing expected columns")
        for row in reader:
            model, image_id = row["model"], row["image_id"]
            if model not in by_model:
                p.error(f"Unknown model: {model}")
            if image_id in by_model[model]:
                p.error(f"Duplicate image ID {image_id} for {model}")
            try:
                values = {k: float(row[k]) for k in METRICS}
            except ValueError as exc:
                p.error(f"Non-numeric metric for image {image_id}: {exc}")
            if not ((math.isfinite(values["psnr_db"]) or values["psnr_db"] == math.inf)
                    and math.isfinite(values["rgb_ssim"])
                    and math.isfinite(values["lpips_alex"])):
                p.error(f"Invalid metric values: {model} {image_id} {values}")
            by_model[model][image_id] = values

    ids = set(by_model["grayscale"])
    if not ids or any(set(by_model[model]) != ids for model in MODELS):
        p.error("Models must be scored on identical image IDs")
    if len(ids) != 128:
        p.error(f"Expected 128 matched images, got {len(ids)}")

    summary = []
    for model in MODELS:
        vals = list(by_model[model].values())
        exact_matches = sum(math.isinf(x["psnr_db"]) for x in vals)
        finite_psnr = [x["psnr_db"] for x in vals if math.isfinite(x["psnr_db"])]
        # skimage PSNR = 10*log10(1 / MSE) for RGB in [0,1], data_range=1.
        # All exports are 256x256 RGB: each per-image MSE has equal weight.
        image_mses = [0.0 if math.isinf(x["psnr_db"]) else 10 ** (-x["psnr_db"] / 10)
                      for x in vals]
        pooled_mse = mean(image_mses)
        pooled_psnr = math.inf if pooled_mse == 0 else -10 * math.log10(pooled_mse)
        ssim = [x["rgb_ssim"] for x in vals]
        lpips = [x["lpips_alex"] for x in vals]
        summary.append({
            "model": model,
            "n": len(vals),
            "psnr_dataset_db": f"{pooled_psnr:.6f}",
            "psnr_finite_image_mean_db": f"{mean(finite_psnr):.6f}" if finite_psnr else "",
            "psnr_exact_match_count": exact_matches,
            "rgb_ssim_mean": f"{mean(ssim):.6f}",
            "rgb_ssim_std_sample": f"{stdev(ssim):.6f}",
            "lpips_alex_mean": f"{mean(lpips):.6f}",
            "lpips_alex_std_sample": f"{stdev(lpips):.6f}",
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print("Matched COCO validation (128 images; not an independent test):")
    for row in summary:
        print(f"{row['model']:12s} | dataset PSNR={row['psnr_dataset_db']} dB | "
              f"RGB SSIM={row['rgb_ssim_mean']} | LPIPS-Alex={row['lpips_alex_mean']} | "
              f"perfect PSNR images={row['psnr_exact_match_count']}")
    print("Saved:", args.output)
    print("Note: dataset PSNR pools per-image RGB MSE; it is not the arithmetic mean of PSNR in dB.")


if __name__ == "__main__":
    main()
