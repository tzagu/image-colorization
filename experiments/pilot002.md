# Pilot 002 — Mini-batch CNN colourization and validation

**Date:** 2026-10-31  
**Status:** Completed (engineering smoke test)  
**Cluster:** Nibi, Digital Research Alliance of Canada / SHARCNET  
**Slurm job:** `25731251`  
**Implementation:** `src/training/train_pilot002.py`  
**Batch script:** `slurm/pilot002.sh`

## Objective

Extend Pilot 001 from a single photograph to a small image collection, confirming that the existing CNN can:

1. Train with mini-batches and shuffled training data.
2. Evaluate a held-out validation split without gradient updates.
3. Record epoch-level training and validation losses.
4. Save a model checkpoint, run configuration and representative images.
5. Complete successfully on Nibi using a scheduled GPU allocation.

**This is a pipeline smoke test, not a model-quality benchmark.**

## Pilot data and provenance

- Source: Hugging Face dataset mirror [`finedet/coco2017`](https://huggingface.co/datasets/finedet/coco2017), exposing COCO 2017 `train` and `validation` splits.
- Subset: **24 training images** selected from the mirror's `train` split and **8 validation images** from its `validation` split.
- Selection method: fixed 100-row windows, pseudorandom selection with seed 42 and split-specific offsets. Images annotated with the COCO *person* category were excluded as a lightweight filter; this does **not** guarantee that every image contains no people.
- Download/preparation script: `scripts/prepare_pilot002.py`.
- Sample provenance: `data/manifest.json` on the cluster (generated from the local `manifest.json`); contains the selected row indices and SHA-256 hashes of downloaded source image bytes.
- Local image folder: `~/cv-dataset-check/pilot002/` (not version-controlled).
- Nibi data folder: `$SCRATCH/cv-colourization/pilot002/data/`.
- Preprocessing: resize/centre-crop to 128 × 128 pixels, RGB to CIELAB, normalized lightness and chromaticity channels.

The samples were verified locally: **24 valid training JPEGs, 8 valid validation JPEGs, and the manifest**. This tiny convenience sample is not representative of COCO's full distribution and must not be used as the final research sampling strategy.

## Model and training configuration

| Parameter | Value |
|---|---|
| Model | Existing U-Net-style `ColorizationCNN` from Pilot 001 |
| Input | Normalized CIELAB `L` channel |
| Prediction | Normalized CIELAB `ab` channels |
| Image size | 128 × 128 |
| Epochs | 5 |
| Batch size | 4 |
| Optimization | Adam, learning rate `0.001` |
| Loss | L1 loss (mean absolute error on normalized `ab` channels) |
| Random seed | 42 |
| Validation | `model.eval()` with gradients disabled; no optimizer update |
| Checkpoint | Final epoch (not automatically best validation epoch) |

Pilot 002 retained the same CNN architecture as Pilot 001. Local one-epoch CPU smoke test succeeded before GPU submission.

## Compute environment

| Resource | Value |
|---|---|
| Slurm account | `def-dayem_gpu` |
| Node | `g30.nibi.sharcnet` |
| GPU | NVIDIA H100 80GB HBM3 MIG 1g.10gb |
| CPU request | 2 |
| Memory request | 4 GiB |
| Time limit | 10 minutes |
| PyTorch | 2.14.1 |
| Job status | `COMPLETED` |
| Exit code | `0:0` |
| Total wall time | 53 seconds |
| Python `srun` step | 29 seconds |

## Recorded training results

| Epoch | Train L1 loss | Validation L1 loss |
|---:|---:|---:|
| 1 | 0.099665 | 0.087236 |
| 2 | 0.067361 | 0.067702 |
| 3 | 0.057974 | 0.068624 |
| 4 | 0.058686 | **0.066564** |
| 5 | **0.056589** | 0.067673 |

- Training loss decreased by approximately **43%** from epoch 1 to epoch 5.
- Validation loss improved from 0.087236 to 0.067673; the lowest observed validation loss was at **epoch 4**.
- These five epochs and eight validation images are insufficient to establish generalization or diagnose overfitting reliably.

## Artifacts

Stored on Nibi in `$SCRATCH/cv-colourization/pilot002/outputs/pilot002/`:

- `checkpoint.pt` — final model and optimizer state, last epoch metrics, and configuration (~23 MB).
- `losses.csv` — train/validation losses for all five epochs.
- `run_config.json` — resolved run settings.
- `prediction.png` — colourization of the first held-out validation image.
- `reference.png` — true-colour reconstruction of that validation image.

The training log is `logs/pilot002-25731251.out` relative to the Pilot 002 folder. Dataset images, logs and model checkpoints are **not to be committed to GitHub**.

## Qualitative observation

The saved comparison depicts a cat. The predicted image preserves edges, texture and lightness but has very muted, near-neutral colouring compared with the orange-and-white reference. Much of this structural preservation is inherited from reusing the input `L` channel, rather than evidence of accurate colour prediction. This result is expected from a five-epoch smoke test with only 24 training images. No claim of perceptual quality or realistic colourization is made.

## Outcome and next actions

**Passed:** multi-image ingestion, batching, training loop, held-out validation, loss logging, GPU execution and artifact generation.

**Not yet demonstrated:** accurate colourization, statistically meaningful evaluation, robust performance across datasets or GAN training.

Next: **Pilot 003** — implement a conditional GAN (reusing the CNN-style generator where practical) and validate small COCO, Places365 and ImageNet samples before launching the six-run rehearsal.
