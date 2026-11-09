# Places365 — Data Preparation and Pending Model Training

**Last updated:** 2026-11-09  
**Nibi workspace:** `$SCRATCH/cv-colourization/final-places365`  
**Training array:** `26632078`  
**State at last check:** **PENDING**, both tasks; `ReqNodeNotAvail, UnavailableNodes:u3`.

## Objective

Prepare a scene-category-aware Places365 subset and train comparable CNN and conditional GAN colourization models using the same architecture and experiment settings as COCO-Stuff.

## Data acquisition and selection

- Source mirror: `ljnlonoljpiljm/places365-256px` (Hugging Face), approximately **1,803,460** training rows.
- Initial category discovery via Hugging Face `/rows` API encountered **HTTP 503**, so the workflow switched to direct Parquet shards.
- Download job `26615189` completed successfully and retrieved **39 Parquet shards** (approximately **23 GiB** on Nibi).
- Extraction job `26618092` completed `0:0` in **8m 05s**.
- Parquet schema: `image` struct containing `bytes` and `path`, plus integer `label`.
- Extracted **8,000 training** and **1,000 validation** JPEGs across all **365 scene labels**.
- The extraction script stored `data/selection_manifest.json` recording the source selection.

### Important split limitation

The mirror exposed only a **training** split. Accordingly, the `data/validation/` examples were *held out from that training split*, **not** taken from the official Places365 validation split. They are disjoint from the selected training images, but should not be described as official validation images in the report.

The sampler targeted approximately even representation across 365 scene categories; this is a deliberately balanced subset rather than an unmodified sample of the source dataset's natural class frequencies.

## Training configuration

Both tasks use **8,000 training images**, **1,000 held-out validation images**, **10 epochs**, **128 × 128** images, **batch size 4** and **seed 42**. The CNN learning rate is `0.001`; the GAN uses generator/discriminator learning rates `0.0002` and `lambda_l1=100`.

| Task | Training entry point | Output directory | Last confirmed state |
|---|---|---|---|
| `26632078_0` — CNN | `src.training.train_cnn_final` | `outputs/places365_cnn_8k` | Pending GPU allocation |
| `26632078_1` — GAN | `src.training.train_gan_pilot003` | `outputs/places365_gan_8k` | Pending GPU allocation |

The job requests an H100 MIG 1g.10gb GPU and runs the two tasks sequentially (`--array=0-1%1`). At the last `sacct`/`squeue` check **no training had begun**, so no model outcome or validation loss should be inferred.

## Verify when the job runs

From Nibi:

```bash
sacct -j 26632078 --format=JobID,State,ExitCode,Elapsed
cd "$SCRATCH/cv-colourization/final-places365"
for log in logs/places-final-26632078_*.out; do
  test -f "$log" || continue
  echo "=== $log ==="
  tail -n 20 "$log"
done
ls -lh outputs/places365_cnn_8k/ outputs/places365_gan_8k/ 2>/dev/null
```

Record best epoch, best validation L1, checkpoint filenames, runtime and qualitative colourization examples only after successful completion.

## Known limitations / follow-up

- Mirror-derived held-out validation is not the official benchmark split.
- Balanced sampling may alter the natural training distribution.
- A separate test set will be needed for an unbiased final generalization claim.
- PSNR, RGB SSIM and LPIPS are **pending** for this dataset.

**Linked records:** `experiments/results.md` and `experiments/evaluation.md`.
