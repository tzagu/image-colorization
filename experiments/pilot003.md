# Pilot 003 — Conditional GAN GPU smoke test

**Date:** October 31, 2026  
**Cluster:** Nibi (Digital Research Alliance of Canada)  
**Slurm job ID:** `25740053`  
**Outcome:** Functional smoke test passed

## Purpose

Confirm that a conditional GAN colourization pipeline—using the existing `ColorizationCNN` architecture as a newly initialized generator alongside a convolutional discriminator—runs through adversarial training, generator reconstruction training, validation, and artifact saving on an allocated GPU. The GAN run is independent of the CNN-only training runs.

## Data and experiment settings

- Source: the 32-image COCO 2017 pilot sample, selected with a recorded manifest.
- Training images: 24 from the COCO training split.
- Validation images: 8 from the COCO validation split.
- Input resolution: 128 × 128.
- Batch size: 4.
- Epochs: 3.
- Generator: `ColorizationCNN` (predicts Lab chromaticity from lightness).
- Discriminator: conditional convolutional discriminator.
- Training losses: discriminator classification, generator adversarial loss, and generator L1 reconstruction loss.
- Validation measurement: generator L1 reconstruction loss.

## Computing environment

- Slurm account: `def-dayem_gpu`.
- GPU: NVIDIA H100 80GB HBM3 MIG 1g.10gb.
- PyTorch: 2.14.1.
- Slurm state: `COMPLETED`.
- Exit code: `0:0`.
- Total job elapsed: 44 seconds; Python step: 25 seconds.

## GPU training results

| Epoch | Discriminator loss | Generator adversarial loss | Generator L1 loss | Validation L1 loss |
|---|---:|---:|---:|---:|
| 1 | 0.675105 | 0.797421 | 0.130413 | 0.134071 |
| 2 | 0.628649 | 0.921891 | 0.095882 | 0.099644 |
| 3 | 0.538314 | 1.088106 | 0.068583 | 0.079403 |

Reconstruction losses decreased over these three epochs. Discriminator loss decreased while the generator's adversarial loss increased; these values alone do not establish whether the GAN is stable or visually superior.

## Qualitative examination

One saved prediction showed a cat whose reference photograph has orange-and-white fur. The GAN reproduced the scene structure, primarily because the original lightness channel is preserved during Lab reconstruction, but most of the predicted fur remained desaturated and greyish.

For illustration only, average HSV saturation of the saved 128 × 128 PNGs was approximately:

| Image | Mean saturation (0–255) |
|---|---:|
| Pilot 002 CNN prediction (5 epochs) | 15.2 |
| Pilot 003 GAN prediction (3 epochs) | 21.0 |
| Reference | 40.9 |

The same reference image was used in both pilots. These observations are **not** evidence of general superiority: training duration differs, sample size is extremely small, and saturation is not a model-quality metric.

## Conclusion and follow-up

**The functional GAN GPU smoke test passed.** Generator and discriminator optimization, independent validation, logging, and completion under Slurm were exercised successfully. Colour fidelity remains limited, as expected with only 24 training images and three epochs.

Next, prepare reproducible mini-subsets of COCO, Places365, and ImageNet; verify common preprocessing and train/validation separation; then rehearse all six architecture–dataset configurations before scaling up.

**Data hygiene:** Keep raw images, checkpoints, tokens, and full prediction artifacts outside GitHub. The markdown report may be version-controlled.
