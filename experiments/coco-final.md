# COCO-Stuff — Initial Full-Scale CNN and GAN Runs

**Last updated:** 2026-11-09  
**Nibi workspace:** `$SCRATCH/cv-colourization/final-coco`  
**Slurm array:** `26538819`  
**State:** Both initial runs completed successfully; colour-quality tuning and full evaluation remain.

## Objective

Train the first two full-scale baseline models on a reproducibly selected COCO 2017 image subset using COCO-Stuff semantic masks for class-aware sampling. Assess basic training stability, reconstruction loss and qualitative colourization.

## Data

| Split | Images |
|---|---:|
| Training | 8,000 |
| Validation | 1,000 |

Images came from COCO 2017, with COCO-Stuff annotation masks used for category-aware selection. The recorded selection covered **171 observed semantic classes** in both splits. The source images, annotation archives, selected JPEGs and `data/selection_manifest.json` reside under the Nibi workspace, not in Git.

Sampling was designed for category coverage, not exact equal frequency: COCO-Stuff images can contain multiple semantic categories.

## Configuration

| Parameter | CNN | Conditional GAN |
|---|---|---|
| Image dimensions | 128 × 128 | 128 × 128 |
| Batch size | 4 | 4 |
| Epochs | 10 | 10 |
| Seed | 42 | 42 |
| Learning rate | 0.001 | G: 0.0002, D: 0.0002 |
| Reconstruction loss | L1 | L1 with weight 100 plus adversarial loss |
| Accelerator | H100 MIG 1g.10gb | H100 MIG 1g.10gb |
| Training entry point | `src.training.train_cnn_final` | `src.training.train_gan_pilot003` |

The CNN and GAN were trained independently; the GAN generator did not simply inherit the final trained CNN weights.

## Training outcomes

| Run | Slurm task | State | Best validation L1 ↓ | Epoch | Elapsed | Best checkpoint |
|---|---|---|---:|---:|---|---|
| CNN | `26538819_0` | COMPLETED (`0:0`) | **0.072350** | 9 | 12m 25s | `outputs/coco_cnn_8k/best_cnn.pt` |
| GAN | `26538819_1` | COMPLETED (`0:0`) | **0.078346** | 6 | 15m 08s | `outputs/coco_gan_8k/best_generator.pt` |

The CNN's training loss reduced from `0.075213` at epoch 1 to `0.073391` at epoch 10. The GAN's validation L1 varied noticeably across epochs (best `0.078346` at epoch 6; epoch 10 `0.086013`). The checkpoint files were checked on Nibi and were each approximately **7.5 MB**.

Other recorded run artifacts include `checkpoint.pt`, `losses.csv`, `run_config.json`, `prediction.png` and `reference.png` under each run's output folder.

## Qualitative assessment

After downloading the best checkpoints, eight common photos were colourized with `scripts/colorize.py` and compared with their RGB references.

- **CNN:** coherent shapes/lightness but largely low-saturation grey, beige or sepia colourization; weak recovery of characteristic object colours.
- **GAN:** more colour variation in some regions, but occasional implausible green/cyan hues and unstable colour assignments.
- **Interpretation:** retaining the input luminance naturally preserves much of the visual structure. This is not evidence of accurate colour prediction.

A Lab-to-RGB conversion warning about negative intermediate values being clipped appeared in the GAN logs; the run still completed successfully.

## Eight-image diagnostic metrics (not final test scores)

| Metric | CNN mean | CNN std | GAN mean | GAN std |
|---|---:|---:|---:|---:|
| PSNR (dB) ↑ | 24.1564 | 5.0423 | 23.1934 | 5.1489 |
| RGB SSIM ↑ | 0.9338 | 0.0453 | 0.9154 | 0.0485 |
| LPIPS (AlexNet) ↓ | 0.1606 | 0.0982 | 0.1939 | 0.0967 |

Both models were evaluated on the same **eight Pilot 002 validation images**, after project-standard 128 × 128 LAB preprocessing. Their independence from the subsequent 8,000/1,000 selection has not been verified. **These metrics are diagnostics only**, not report-ready estimates of generalization performance.

## Limitations and next actions

- Training lasted 10 epochs; low reconstruction loss did not produce vivid or consistently correct object colours.
- Validate on an appropriately held-out **test** split independent of training and checkpoint selection.
- Report PSNR/SSIM/LPIPS on a larger representative evaluation set, ideally including uncertainty and qualitative examples.
- Evaluate historical photographs qualitatively only when original ground-truth colour is unavailable.
- Preserve the initial checkpoints as baselines before conducting colour-quality tuning.

**Linked records:** `experiments/results.md` and `experiments/evaluation.md`.
