# ImageNet-1K — Data Preparation and Pending Model Training

**Last updated:** 2026-11-09  
**Nibi workspace:** `$SCRATCH/cv-colourization/final-imagenet`  
**Training array:** `26640921`  
**State at last check:** **PENDING**, both tasks; `ReqNodeNotAvail, UnavailableNodes:u3`.

## Objective

Create a class-balanced subset of ImageNet-1K containing every one of its 1,000 object labels, while preserving the official train/validation split, then train CNN and conditional GAN colourization models under the same hyperparameters as the other datasets.

## Data acquisition and preparation

The authorized gated Hugging Face dataset `ILSVRC/imagenet-1k` was accessed from a locally authenticated Ubuntu environment. No access token was copied to Nibi.

The repository exposed **294 training Parquet shards** (about **146.5 GB**) and **14 validation shards** (about **6.7 GB**). Instead of downloading all shards, the preparation script read labels from an expanding prefix until every class had sufficient candidates:

- **6 training shards:** enough to select **8 images per class**.
- **3 official validation shards:** enough to select **1 image per class**.
- Final selection: **8,000 training images + 1,000 official validation images**, across **all 1,000 classes**.
- The script reused 463 previously extracted training JPEGs and created a reproducible `selection_manifest.json`.
- The extracted JPEGs and manifest were transferred via `rsync` to Nibi; Nibi file counts were verified as `8000` and `1000`, with a reported data directory size of **788 MB**.

**Sampling caveat:** While class counts are balanced and validation uses the official ImageNet split, selected candidates came from the first downloaded shards rather than a uniform random draw over every shard. Report this selection limitation accurately.

### Low-resolution source images

Ten selected training images triggered warnings because their shortest image side was under 64 pixels (examples include 82 × 56 and 50 × 38). The extraction script retained them for compatibility with the existing pipeline rather than quietly reducing class coverage. This is a documented source-quality limitation and should be revisited during final evaluation or sensitivity analysis.

## Training configuration

| Parameter | CNN | Conditional GAN |
|---|---|---|
| Training / validation images | 8,000 / 1,000 | 8,000 / 1,000 |
| Image resolution | 128 × 128 | 128 × 128 |
| Batch size / seed | 4 / 42 | 4 / 42 |
| Epochs planned | 10 | 10 |
| Learning rate | 0.001 | G: 0.0002, D: 0.0002 |
| Reconstruction weight | — | `lambda_l1=100` |

| Task | Training entry point | Intended output directory | Last confirmed state |
|---|---|---|---|
| `26640921_0` — CNN | `src.training.train_cnn_final` | `outputs/imagenet_cnn_8k` | Pending GPU allocation |
| `26640921_1` — GAN | `src.training.train_gan_pilot003` | `outputs/imagenet_gan_8k` | Pending GPU allocation |

Both Slurm tasks request an H100 MIG 1g.10gb GPU, run sequentially and save outputs separately. At the last check neither task had started, so no result values or checkpoint availability are claimed.

## Verify when the job runs

```bash
sacct -j 26640921 --format=JobID,State,ExitCode,Elapsed
cd "$SCRATCH/cv-colourization/final-imagenet"
for log in logs/imagenet-final-26640921_*.out; do
  test -f "$log" || continue
  echo "=== $log ==="
  tail -n 20 "$log"
done
ls -lh outputs/imagenet_cnn_8k/ outputs/imagenet_gan_8k/ 2>/dev/null
```

## Pending work

- Verify both trained checkpoints and report actual best epoch, validation L1 and runtime.
- Generate matched qualitative comparisons against the ImageNet official validation references.
- Compute PSNR, RGB SSIM and LPIPS on a declared evaluation split.
- Use a separate final test set when possible to distinguish checkpoint selection from unbiased evaluation.
- Document handling of low-resolution images and potential source-shard selection bias.

**Linked records:** `experiments/results.md` and `experiments/evaluation.md`.
