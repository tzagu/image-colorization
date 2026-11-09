# Pilot 004 — Six-Configuration GPU Training Rehearsal

**Date:** November 8, 2026  
**Cluster:** Nibi, Digital Research Alliance of Canada  
**Slurm Job Array:** `26531176`  
**Status:** Successful — 6/6 experiments completed

## 1. Objective

Verify that both colourization architectures can train and validate successfully using all three selected datasets:

- COCO-Stuff (COCO 2017 images)
- Places365
- ImageNet-1K

This experiment serves as the final infrastructure rehearsal before full-scale model training.

## 2. Experimental Setup

Each experiment used:

| Parameter | Value |
|---|---|
| Training images | 24 |
| Validation images | 8 |
| Image resolution | 128 × 128 |
| Batch size | 4 |
| Epochs | 1 |
| Random seed | 42 |
| GPU | NVIDIA H100 MIG 1g.10gb |
| Training framework | PyTorch 2.14.1 |

The datasets were prepared as small functional-test subsets. Places365 and ImageNet used eight selected categories, with three training images and one validation image per category.

The Places365 pilot validation images were held out from its training mirror. ImageNet and COCO used separate dataset splits.

### Architectures

**CNN**

- U-Net-style encoder-decoder
- L1 reconstruction loss
- Adam optimizer
- Learning rate: 0.001

**Conditional GAN**

- CNN generator using the same base architecture
- Conditional PatchGAN discriminator
- Adversarial loss combined with L1 reconstruction loss
- Generator and discriminator learning rates: 0.0002
- L1 loss weight: 100

All six experiments were executed through a Slurm job array with a concurrency limit of one GPU task.

## 3. Results

| Dataset | Architecture | Training L1 | Validation L1 | Runtime |
|---|---|---:|---:|---:|
| COCO | CNN | 0.099665 | 0.087117 | 26s |
| COCO | GAN | 0.130413 | 0.134071 | 15s |
| Places365 | CNN | 0.135336 | 0.104832 | 27s |
| Places365 | GAN | 0.163498 | 0.142897 | 17s |
| ImageNet-1K | CNN | 0.134013 | 0.117375 | 18s |
| ImageNet-1K | GAN
