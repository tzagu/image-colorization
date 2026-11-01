#!/bin/bash
#SBATCH --job-name=cv-pilot001
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/pilot001-%j.out

set -euo pipefail

module load python
source "$HOME/.virtualenvs/cv-train/bin/activate"

cd "$SCRATCH/cv-colourization/pilot001"

echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"

# Confirm GPU availability before training
python - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA GPU is unavailable"
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY

# Run our existing CNN training pipeline
srun python -m src.training.train \
    --image data/000000000139.jpg \
    --epochs 3 \
    --device cuda \
    --output outputs/pilot001

echo "Pilot 001 completed successfully."

