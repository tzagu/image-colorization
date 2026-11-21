# Image Colourization — Presentation Summary

*21 November 2026 · Preliminary results*

## What happened

We trained **six colourization models from scratch**: CNN and conditional GAN architectures on **COCO, Places365, and ImageNet-1K** (8,000 training / 1,000 validation images per dataset; 128×128; 10 epochs). All six trained successfully, but their colour predictions were often **grey, sepia or weakly saturated**, even when numerical scores appeared good.

We then evaluated a **pretrained DDColor-L model** and fine-tuned its decoder on COCO images. It generally gave stronger colour predictions, and the fine-tuned version improved the measured image-quality scores. **DDColor is a separate pretrained extension, not one of the six CNN/GAN models.**

## Original six models — comparison

Results below are means over the **same eight COCO photographs**, evaluated at 128×128. These are **exploratory results**, not an independent final test; possible overlap with development images has not been ruled out.

| Training dataset | Model | PSNR ↑ (dB) | RGB SSIM ↑ | LPIPS ↓ | Best val. ab-L1 ↓ |
|---|---|---:|---:|---:|---:|
| COCO | CNN | 24.156 | 0.9338 | 0.1606 | 0.072350 |
| COCO | GAN | 23.193 | 0.9154 | 0.1939 | 0.078346 |
| Places365 | CNN | 23.596 | 0.9277 | 0.1890 | 0.066360 |
| Places365 | GAN | 23.981 | 0.9375 | 0.1837 | 0.069392 |
| ImageNet-1K | CNN | 23.877 | 0.9368 | 0.1647 | 0.076968 |
| ImageNet-1K | GAN | 24.471 | 0.9419 | 0.1877 | 0.081314 |

**Takeaway:** CNN achieved lower best validation L1 than GAN on each dataset. ImageNet GAN scored highest on PSNR/SSIM in this small shared-image comparison; COCO CNN had the best LPIPS. Yet the colourized images often looked nearly grey. **A high SSIM does not necessarily mean correct colours.** The L1 column uses different validation sets for each dataset, so it is not a dataset ranking.

## DDColor-L — before and after fine-tuning

Scores on the **same 128 COCO validation images** at 256×256:

| Method | Dataset PSNR ↑ (dB) | RGB SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Grayscale | 20.930 | 0.9152 | 0.2234 |
| Pretrained DDColor-L | 21.917 | 0.8882 | 0.1364 |
| **Fine-tuned DDColor-L (600 steps)** | **23.483** | **0.9218** | **0.1211** |

Fine-tuning improved PSNR by **1.57 dB**, SSIM by **0.0336**, and LPIPS by **11.3%** (lower is better) compared with pretrained DDColor-L. These are **validation**, not independent test, results. This table uses pooled-MSE dataset PSNR, while the six-model table uses mean per-image PSNR; **do not compare the two tables directly**.

## Sample images — individual slide-ready PNGs

The **26 selected PNGs** below are saved as separate labeled images. Open a link to access one image at its full file resolution; the labels identify the model and training dataset. These are available in the repository under [`figures/original-six/`](figures/original-six/) and [`figures/ddcolor/`](figures/ddcolor/).

### Original six CNN/GAN models — 18 images

Three *COCO pilot photographs* were each colourized by all six original models (128×128 native predictions). **COCO, Places365 and ImageNet identify the training dataset**, not the source of the displayed photograph. The samples are exploratory and not a verified independent test.

| Photograph | COCO CNN | COCO GAN | Places365 CNN | Places365 GAN | ImageNet CNN | ImageNet GAN |
|---|---|---|---|---|---|---|
| **Cat** (`000511`) | [COCO CNN](figures/original-six/validation_000511__coco_cnn__original_labeled.png) | [COCO GAN](figures/original-six/validation_000511__coco_gan__original_labeled.png) | [Places365 CNN](figures/original-six/validation_000511__places365_cnn__original_labeled.png) | [Places365 GAN](figures/original-six/validation_000511__places365_gan__original_labeled.png) | [ImageNet CNN](figures/original-six/validation_000511__imagenet_cnn__original_labeled.png) | [ImageNet GAN](figures/original-six/validation_000511__imagenet_gan__original_labeled.png) |
| **Laptop** (`000557`) | [COCO CNN](figures/original-six/validation_000557__coco_cnn__original_labeled.png) | [COCO GAN](figures/original-six/validation_000557__coco_gan__original_labeled.png) | [Places365 CNN](figures/original-six/validation_000557__places365_cnn__original_labeled.png) | [Places365 GAN](figures/original-six/validation_000557__places365_gan__original_labeled.png) | [ImageNet CNN](figures/original-six/validation_000557__imagenet_cnn__original_labeled.png) | [ImageNet GAN](figures/original-six/validation_000557__imagenet_gan__original_labeled.png) |
| **Building and clock** (`000517`) | [COCO CNN](figures/original-six/validation_000517__coco_cnn__original_labeled.png) | [COCO GAN](figures/original-six/validation_000517__coco_gan__original_labeled.png) | [Places365 CNN](figures/original-six/validation_000517__places365_cnn__original_labeled.png) | [Places365 GAN](figures/original-six/validation_000517__places365_gan__original_labeled.png) | [ImageNet CNN](figures/original-six/validation_000517__imagenet_cnn__original_labeled.png) | [ImageNet GAN](figures/original-six/validation_000517__imagenet_gan__original_labeled.png) |

### DDColor-L fine-tuning — 8 images

Two distinct COCO validation photographs, each with its grayscale input, pretrained DDColor-L prediction, fine-tuned DDColor-L prediction (step 600) and reference colour photograph. These are **validation examples**, not a separate held-out test. Native source predictions are 256×256; slide tiles include captions.

| Photograph | Grayscale | Pretrained | Fine-tuned (step 600) | Reference |
|---|---|---|---|---|
| **Railway platform** (`000000356427`) | [Grayscale](figures/ddcolor/coco_000000356427__grayscale.png) | [Pretrained](figures/ddcolor/coco_000000356427__pretrained.png) | [Fine-tuned](figures/ddcolor/coco_000000356427__finetuned.png) | [Reference](figures/ddcolor/coco_000000356427__reference.png) |
| **Street scene** (`000000502336`) | [Grayscale](figures/ddcolor/coco_000000502336__grayscale.png) | [Pretrained](figures/ddcolor/coco_000000502336__pretrained.png) | [Fine-tuned](figures/ddcolor/coco_000000502336__finetuned.png) | [Reference](figures/ddcolor/coco_000000502336__reference.png) |

**Preview — railway platform** (click the image filename above for the individual slide tile):

| Pretrained DDColor-L | Fine-tuned DDColor-L |
|---|---|
| ![Railway: pretrained](figures/ddcolor/coco_000000356427__pretrained.png) | ![Railway: fine-tuned](figures/ddcolor/coco_000000356427__finetuned.png) |

The original six-model examples and DDColor examples are **different source photographs**; do not present them as image-for-image comparisons between architectures. We have not completed the proposed six improved CNN/GAN runs or the historical-photo evaluation.

**Publication note:** All selected photographs come from COCO 2017 imagery. Confirm image-level reuse/redistribution permissions and attribution before pushing images to a public repository. This local image selection does not establish those rights.

## Main points for the presentation

- **Research finding:** Pixel/structural similarity scores can look good even when a colourization model predicts implausibly muted colours.
- **Improvement:** Fine-tuned pretrained DDColor-L improved all three measured metrics on a fixed validation set, but it is a separate model family.
- **Remaining work:** Improved versions of all six CNN/GAN models, a larger independent evaluation, and six-model colourizations of selected historical photographs. Historical photos without known original colours support qualitative analysis, **not ground-truth PSNR/SSIM/LPIPS**.

**Underlying tables:** [six-model metrics](metrics/baselines_common8_exploratory.csv) · [DDColor training history](metrics/ddcolor_v2_validation.csv) · [DDColor evaluation](metrics/ddcolor_val128_corrected.csv).
