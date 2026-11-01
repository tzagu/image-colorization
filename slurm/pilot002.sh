#!/bin/bash
#SBATCH --job-name=cv-pilot002
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/pilot002-%j.out

set -euo pipefail

module load python
source "$HOME/.virtualenvs/cv-train/bin/activate"
cd "$SCRATCH/cv-colourization/pilot002"

echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA GPU is unavailable"
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY

srun python -m src.training.train_pilot002 \
    --train-dir data/train \
    --val-dir data/validation \
    --epochs 5 \
    --batch-size 4 \
    --image-size 128 \
    --seed 42 \
    --device cuda \
    --output outputs/pilot002

echo "Pilot 002 completed successfully."
