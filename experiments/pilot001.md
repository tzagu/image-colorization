
# Pilot 001 — CNN Colourization Smoke Test

**Date:** October 31, 2026  
**Cluster:** Nibi, Digital Research Alliance of Canada  
**Slurm Job ID:** 25713534  
**Result:** Successful

## Objective

Verify the complete CNN colourization pipeline on an HPC GPU:

1. Load a real colour photograph.
2. Convert RGB to CIELAB.
3. Train a CNN to predict the `ab` channels from `L`.
4. Save training losses and a model checkpoint.
5. Generate predicted and reference RGB images.

This is a functional smoke test, not a model-quality evaluation.

## Dataset

- Source: COCO 2017 validation images
- Image ID: `000000000139`
- Training images: 1
- Resolution: 128 × 128
- Preprocessing: aspect-ratio-preserving resize and centre crop

The validation image was used only for this infrastructure test.
It must not be treated as part of the final training dataset.

## Model

- Architecture: Small U-Net-style CNN encoder-decoder
- Parameters: 1,946,338
- Input: 1-channel Lab lightness
- Output: 2-channel Lab chromaticity
- Loss function: L1
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 3
- Batch size: 1
- Random seed: 42

## Computing Resources

- GPU: NVIDIA H100 80GB HBM3 MIG 1g.10gb
- GPU instances: 1
- CPUs requested: 2
- RAM requested: 4 GiB
- Slurm time limit: 10 minutes
- PyTorch: 2.14.1
- CUDA build: 13.2

## Training Results

| Epoch | Training L1 loss |
|---|---:|
| 1 | 0.244192 |
| 2 | 0.228653 |
| 3 | 0.210610 |

**Slurm status:** COMPLETED  
**Exit code:** 0:0  
**Total elapsed time:** 33 seconds  
**Python step elapsed time:** 18 seconds

## Generated Artifacts

- `checkpoint.pt` — model and optimizer states
- `losses.csv` — epoch-level training losses
- `prediction.png` — predicted colourization
- `reference.png` — reconstructed reference image

Outputs are stored outside GitHub.

## Observations

- The GPU was detected successfully.
- All three training epochs completed.
- Training loss decreased across the three epochs.
- Predicted and reference images were generated successfully.
- The predicted colours were not yet realistic, as expected
  after only three updates on one image.

## Conclusion

The end-to-end CNN training pipeline successfully executed on
Nibi through Slurm.

Next: Pilot 002, using multiple training images to test dataset
loading, batching, and repeated optimization.

