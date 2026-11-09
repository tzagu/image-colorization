#!/bin/bash
#SBATCH --job-name=coco-final
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --time=06:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/coco-final-%A_%a.out

set -euo pipefail

module load python
source "$HOME/.virtualenvs/cv-train/bin/activate"
cd "$SCRATCH/cv-colourization/final-coco"

printf 'Job: %s task: %s host: %s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)"
python -u - <<'PY'
import torch
assert torch.cuda.is_available(), 'GPU not available to job'
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
PY

if [[ "$SLURM_ARRAY_TASK_ID" == "0" ]]; then
    NAME="coco_cnn_8k"
    COMMAND=(python -u -m src.training.train_cnn_final
        --train-dir data/train
        --val-dir data/validation
        --output "outputs/$NAME"
        --epochs 10
        --batch-size 4
        --image-size 128
        --learning-rate 0.001
        --seed 42
        --device cuda)
elif [[ "$SLURM_ARRAY_TASK_ID" == "1" ]]; then
    NAME="coco_gan_8k"
    COMMAND=(python -u -m src.training.train_gan_pilot003
        --train-dir data/train
        --val-dir data/validation
        --output "outputs/$NAME"
        --epochs 10
        --batch-size 4
        --image-size 128
        --lr-g 0.0002
        --lr-d 0.0002
        --lambda-l1 100
        --seed 42
        --device cuda)
else
    echo "Unexpected array task ID: $SLURM_ARRAY_TASK_ID" >&2
    exit 2
fi

# Fail safely instead of overwriting an earlier completed run.
if [[ -e "outputs/$NAME" ]]; then
    echo "Output path already exists: outputs/$NAME" >&2
    exit 3
fi

printf 'Starting %s at %s\n' "$NAME" "$(date -Is)"
srun "${COMMAND[@]}"
printf 'Completed %s at %s\n' "$NAME" "$(date -Is)"
