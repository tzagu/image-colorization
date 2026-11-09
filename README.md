# Image Colorization Using CNN and GAN

A Computer Vision research project investigating automatic colourization of grayscale images using two approaches:

1. A CNN-based encoder-decoder model.
2. A conditional Generative Adversarial Network (GAN).

Both approaches use a CNN generator to predict the colour channels of grayscale images in the CIELAB colour space.

## Project Objectives

- Train CNN and GAN colourization models using COCO-Stuff, Places365 and ImageNet-1K.
- Compare their performance using PSNR, SSIM and LPIPS.
- Evaluate colourization quality on historical grayscale photographs.

The planned experiments consist of six independently trained models: two architectures across three datasets.

## Current Progress

| Dataset | CNN | GAN |
|---|---|---|
| COCO-Stuff | Trained | Trained |
| Places365 | Pilot tested | Pilot tested |
| ImageNet-1K | Pilot tested | Pilot tested |

The COCO-Stuff models have been trained using 8,000 training images, 1,000 validation images and 10 epochs.

Both training pipelines are functional. However, the current models still require improvement, particularly in colour accuracy and saturation. These results should be considered initial baselines.

## Repository Structure

- `src/data/` — Dataset loading and image preprocessing
- `src/models/` — CNN and GAN architectures
- `src/training/` — Model training pipelines
- `scripts/` — Dataset preparation and inference utilities
- `slurm/` — Nibi HPC job scripts
- `experiments/` — Experiment notes and results
- `docs/` — HPC setup and technical documentation
- `configs/` — Experiment configuration files

## Running Inference

The `scripts/colorize.py` utility can colourize an individual image or a directory of images using a trained CNN or GAN generator checkpoint.

From the repository root:

```bash
python -m scripts.colorize \
  --checkpoint /path/to/model.pt \
  --input /path/to/images \
  --output /path/to/results
```

For the trained COCO models, use `best_cnn.pt` or `best_generator.pt`.

The script generates colourized images and grayscale-versus-colour comparison images.

**Note:** Trained checkpoints and datasets are not stored in the Git repository. They are maintained separately and can be shared for testing.

## Development Environment

The implementation uses Python, PyTorch, Pillow, NumPy and scikit-image. Training experiments are executed on the Digital Research Alliance of Canada's Nibi HPC cluster using Slurm.

## Project Status

This project is under active development. Additional model training, evaluation results and documentation will be added as experiments progress.
