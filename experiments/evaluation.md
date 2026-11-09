# Colourization Evaluation Protocol and Preliminary Results

**Last updated:** 2026-11-09  
**Code:** `scripts/colorize.py` and `scripts/evaluate_predictions.py`  
**Current scope:** Evaluation pipeline validated on eight COCO pilot images; full-scale/test-set evaluation pending.

## Evaluation design

Each prediction is compared with its corresponding RGB reference photograph after the **same project-standard 128 × 128 preprocessing/crop** as the trained models. Predictions are generated from grayscale input with the original image's lightness channel retained and model-predicted chrominance added in CIELAB space.

### Metrics

| Metric | Reported value | Interpretation |
|---|---|---|
| **PSNR** | dB, higher is better | Pixel-level RGB reconstruction fidelity; sensitive to exact colour values |
| **RGB SSIM** | typically 0–1, higher is better | Structural similarity in the converted RGB output; can stay high even for poor predicted hues because luminance is retained |
| **LPIPS (AlexNet)** | distance, lower is better | Perceptual feature distance using a pretrained AlexNet trunk and LPIPS calibration weights |

The current LPIPS implementation uses the `lpips` Python package, `net="alex"`, with CPU execution for the eight-image diagnostic. First use downloaded the AlexNet pretrained weights into the user's local PyTorch cache.

## Preliminary comparison — COCO-Stuff

**Input set:** `~/cv-dataset-check/pilot002/validation` — eight images, used identically for the CNN and GAN.  
**Prediction folders:** `~/cv-dataset-check/coco-final-cnn-test` and `~/cv-dataset-check/coco-final-gan-test`.

| Metric | CNN mean | CNN std | GAN mean | GAN std | Better mean |
|---|---:|---:|---:|---:|---|
| PSNR (dB) ↑ | 24.156419 | 5.042326 | 23.193393 | 5.148881 | CNN |
| RGB SSIM ↑ | 0.933796 | 0.045307 | 0.915429 | 0.048505 | CNN |
| LPIPS (AlexNet) ↓ | 0.160644 | 0.098168 | 0.193942 | 0.096730 | CNN |

All scores above are based on **n = 8** images. The reported standard deviations are those produced by the evaluation script. The results favor the CNN on this small shared diagnostic sample; they are **not** a reliable overall ranking of the two architectures.

### Saved local artifacts

- `~/cv-dataset-check/evaluation/coco-cnn-lpips/metrics.csv`
- `~/cv-dataset-check/evaluation/coco-cnn-lpips/summary.json`
- `~/cv-dataset-check/evaluation/coco-gan-lpips/metrics.csv`
- `~/cv-dataset-check/evaluation/coco-gan-lpips/summary.json`

These are local output paths, not files stored in the repository.

## How to reproduce the eight-image diagnostic

From the repository root, after activating the project's Python environment:

```bash
python -m scripts.evaluate_predictions \
  --input-dir "$HOME/cv-dataset-check/pilot002/validation" \
  --prediction-dir "$HOME/cv-dataset-check/coco-final-cnn-test" \
  --output "$HOME/cv-dataset-check/evaluation/coco-cnn-lpips" \
  --lpips --device cpu

python -m scripts.evaluate_predictions \
  --input-dir "$HOME/cv-dataset-check/pilot002/validation" \
  --prediction-dir "$HOME/cv-dataset-check/coco-final-gan-test" \
  --output "$HOME/cv-dataset-check/evaluation/coco-gan-lpips" \
  --lpips --device cpu
```

For this local environment, TorchVision needed a build matching the CPU-only PyTorch installation (`torch 2.15.0+cpu` with `torchvision 0.29.2+cpu`). This was an environment issue, not a model-training issue.

## Scientific caveats

1. **Data leakage / model selection:** Independence of the eight Pilot 002 images from the subsequent COCO training and validation selections has **not been verified**. Do not call them a held-out final test set without checking source IDs.
2. **Sample size:** Eight images are too few to characterize performance across a heterogeneous dataset.
3. **Fair comparisons:** Compare CNN versus GAN on **the same images** and preprocessing. Aggregate metrics across different datasets should be labeled separately rather than treated as a matched comparison.
4. **Luminance:** The model reuses input lightness. High SSIM can reflect preserved brightness and edges while object colour remains implausible.
5. **Ambiguous colours:** A grayscale scene may have many plausible colour solutions; exact-reference PSNR and SSIM reward matching one photographed coloration and do not fully measure semantic plausibility.
6. **Historical photographs:** Original RGB ground truth generally does not exist; include qualitative evaluation instead of pretending PSNR, SSIM or LPIPS against unknown historical colours are measurable.
7. **Validation versus test:** Using a validation split to choose a best checkpoint and then presenting that split's performance as a final, unbiased test risks optimistic estimates. Prefer a fresh test set.

## Next evaluation milestones

- [ ] Validate source-ID separation for any COCO images used in evaluation.
- [ ] Generate predictions on a much larger, declared evaluation set (and preferably a separate untouched test set).
- [ ] Evaluate Places365 and ImageNet-1K once `26632078` and `26640921` finish and their checkpoints are verified.
- [ ] Export a unified metric table with `n`, mean and standard deviation for each model, plus matched illustrative examples.
- [ ] Preserve per-image scores (`metrics.csv`), model versions, preprocessing details and selected image IDs for reproducibility.
- [ ] Add a qualitative historical-photo gallery, clearly labeled as lacking reference colours.

**Companion:** `experiments/results.md`.
