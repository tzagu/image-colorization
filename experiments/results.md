# Image Colourization — Master Experiment Results

**Last updated:** 2026-11-09  
**Project:** CNN encoder–decoder versus conditional GAN for grayscale image colourization  
**Experiment plan:** 2 architectures × 3 datasets = 6 models

> **Status warning:** The two COCO-Stuff models have completed their initial 10-epoch training. Places365 and ImageNet-1K runs have been **submitted but have not started** as of the last recorded Slurm check. The metrics below are from **eight diagnostic COCO pilot images only**; they are **not final test-set scores**.

## Training progress

| Dataset | Architecture | Training images | Validation images | Epochs | Best validation L1 ↓ | Best epoch | Training state | Job / checkpoint |
|---|---|---:|---:|---:|---:|---:|---|---|
| COCO-Stuff | CNN encoder–decoder | 8,000 | 1,000 | 10 | 0.072350 | 9 | **Completed** | `26538819_0` · `best_cnn.pt` |
| COCO-Stuff | Conditional GAN | 8,000 | 1,000 | 10 | 0.078346 | 6 | **Completed** | `26538819_1` · `best_generator.pt` |
| Places365 | CNN encoder–decoder | 8,000 | 1,000 | 10 planned | — | — | **Pending GPU allocation** | `26632078_0` |
| Places365 | Conditional GAN | 8,000 | 1,000 | 10 planned | — | — | **Pending GPU allocation** | `26632078_1` |
| ImageNet-1K | CNN encoder–decoder | 8,000 | 1,000 | 10 planned | — | — | **Pending GPU allocation** | `26640921_0` |
| ImageNet-1K | Conditional GAN | 8,000 | 1,000 | 10 planned | — | — | **Pending GPU allocation** | `26640921_1` |

**Shared configuration:** 128 × 128 input, batch size 4, seed 42. CNN learning rate `0.001`; GAN generator/discriminator learning rates `0.0002`, reconstruction weight `lambda_l1=100`. COCO job arrays ran on a Nibi NVIDIA H100 MIG 1g.10gb GPU. The Places365 and ImageNet arrays request the same GPU configuration.

**COCO runtime:** CNN `00:12:25`; GAN `00:15:08` (Slurm job elapsed time, not pure training compute time).

## Preliminary COCO diagnostic evaluation

**Evaluation source:** Eight JPEGs from `~/cv-dataset-check/pilot002/validation`; both models evaluated on the same images after the project's 128 × 128 LAB preprocessing. These images have **not been established as an independent holdout** relative to the later full-scale training/validation selections.

| Metric | CNN | GAN | Preferred direction |
|---|---:|---:|---|
| PSNR, mean (dB) | **24.1564** | 23.1934 | Higher |
| RGB SSIM, mean | **0.9338** | 0.9154 | Higher |
| LPIPS (AlexNet), mean | **0.1606** | 0.1939 | Lower |
| Images | 8 | 8 | — |

**Interpretation:** The CNN has better average reconstruction and perceptual distances on these eight samples. Visual inspection found both models to be weak at object-specific colour assignment; the CNN often desaturates scenes, whereas the GAN can introduce implausible green/cyan hues. Avoid generalizing from this small diagnostic sample.

## Dataset preparation

| Dataset | Training | Validation | Coverage and split provenance | Preparation status |
|---|---:|---:|---|---|
| COCO-Stuff / COCO 2017 | 8,000 | 1,000 | Class-aware selection using COCO-Stuff masks; 171 observed semantic classes covered in both subsets | Complete |
| Places365 | 8,000 | 1,000 | All 365 scene labels; validation held out from source **training** split, **not** official Places365 validation | Complete |
| ImageNet-1K | 8,000 | 1,000 | Eight train and one **official validation** image per class across all 1,000 labels | Complete |

## Pending work

- [ ] Confirm Slurm GPU-node availability and completion of `26632078` (Places365) and `26640921` (ImageNet-1K); do not claim training success until checkpoint/log checks pass.
- [ ] Gather each model's best validation L1, best epoch, elapsed time and exact checkpoint path.
- [ ] Run inference on the full prepared evaluation selection for each model and compute PSNR, RGB SSIM and LPIPS with the same preprocessing.
- [ ] Prefer a **separate, previously unseen test set** for final reporting; do not reuse the model-selection validation set as an unbiased final test.
- [ ] Compare models fairly on matched image sets, and avoid treating cross-dataset aggregate scores as a controlled head-to-head comparison.
- [ ] Generate consistent qualitative figures, including historical grayscale photographs (which have no true reference colours and therefore cannot receive meaningful reference-based PSNR/SSIM/LPIPS scores).
- [ ] Share checkpoints or an accessible inference workflow with Dominique; large model weights and dataset files are excluded from Git.

## Reproducibility pointers

- Pilot notes: `experiments/pilot001.md` through `experiments/pilot004.md`
- Dataset preparation: `scripts/select_coco_stuff.py`, `scripts/extract_coco_selected.py`, `scripts/extract_places_parquet.py`, `scripts/prepare_imagenet_final.py`
- Training: `src/training/train_cnn_final.py`, `src/training/train_gan_pilot003.py`
- Inference: `scripts/colorize.py`
- Metric implementation: `scripts/evaluate_predictions.py`
- Detailed records: `experiments/coco-final.md`, `experiments/places365-final.md`, `experiments/imagenet-final.md`, `experiments/evaluation.md`

*File references are paths in the local project repository. Preparation scripts should be committed from the local working copy after verification; do not commit source datasets, checkpoints, personal cache paths or credentials.*
