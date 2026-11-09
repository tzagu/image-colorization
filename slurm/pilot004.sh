#!/bin/bash
#SBATCH --job-name=cv-pilot004
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --time=00:10:00
#SBATCH --array=0-5%1
#SBATCH --output=logs/pilot004-%A_%a.out

set -euo pipefail

# Submit from $SCRATCH/cv-colourization/pilot004, where logs/ already exists.
cd "$SCRATCH/cv-colourization/pilot004"
module load python
source "$HOME/.virtualenvs/cv-train/bin/activate"

# Six independent one-epoch experiments; only one array task runs at a time.
DATASETS=(coco coco places365 places365 imagenet imagenet)
MODELS=(cnn gan cnn gan cnn gan)
TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit this script using sbatch as a Slurm array}"
DATASET="${DATASETS[$TASK_ID]}"
MODEL="${MODELS[$TASK_ID]}"

case "$DATASET" in
    coco)
        TRAIN_DIR="../pilot002/data/train"
        VAL_DIR="../pilot002/data/validation"
        ;;
    places365|imagenet)
        TRAIN_DIR="data/${DATASET}/train"
        VAL_DIR="data/${DATASET}/validation"
        ;;
esac

for dir in "$TRAIN_DIR" "$VAL_DIR"; do
    if [[ ! -d "$dir" ]]; then
        echo "Missing dataset directory: $dir" >&2
        exit 1
    fi
done

OUTPUT="outputs/${DATASET}_${MODEL}"
if [[ -e "$OUTPUT" ]]; then
    echo "Refusing to overwrite existing output directory: $OUTPUT" >&2
    exit 1
fi

echo "Job ID: $SLURM_JOB_ID; array task: $TASK_ID"
echo "Compute node: $(hostname)"
echo "Configuration: $DATASET + $MODEL; one epoch; batch size 4; image size 128"

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA GPU is unavailable"
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY

if [[ "$MODEL" == "cnn" ]]; then
    srun python -m src.training.train_pilot002 \
        --train-dir "$TRAIN_DIR" \
        --val-dir "$VAL_DIR" \
        --output "$OUTPUT" \
        --epochs 1 \
        --batch-size 4 \
        --image-size 128 \
        --seed 42 \
        --device cuda
else
    srun python -m src.training.train_gan_pilot003 \
        --train-dir "$TRAIN_DIR" \
        --val-dir "$VAL_DIR" \
        --output "$OUTPUT" \
        --epochs 1 \
        --batch-size 4 \
        --image-size 128 \
        --seed 42 \
        --device cuda
fi

echo "Pilot 004 finished: ${DATASET}_${MODEL}"
