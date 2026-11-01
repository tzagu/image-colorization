#!/bin/bash
#SBATCH --job-name=cv-pilot003
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/pilot003-%j.out

set -euo pipefail

module load python
source "$HOME/.virtualenvs/cv-train/bin/activate"
cd "$SCRATCH/cv-colourization/pilot003"

echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA GPU is unavailable"
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY

# Reuse Pilot 002's verified COCO mini-dataset without copying it.
srun python -m src.training.train_gan_pilot003 \
    --train-dir ../pilot002/data/train \
    --val-dir ../pilot002/data/validation \
    --epochs 3 \
    --batch-size 4 \
    --image-size 128 \
    --seed 42 \
    --device cuda \
    --output outputs/pilot003

echo "Pilot 003 COCO GAN GPU test completed successfully."
