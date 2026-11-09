#!/bin/bash
#SBATCH --job-name=coco-select
#SBATCH --account=def-dayem_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/coco-select-%j.out

set -euo pipefail
module load python
source "$HOME/.virtualenvs/cv-train/bin/activate"
cd "$SCRATCH/cv-colourization/final-coco"

python scripts/select_coco_stuff.py \
  --annotations-zip downloads/stuffthingmaps_trainval2017.zip \
  --output data/selection_manifest.json \
  --train-count 8000 \
  --val-count 1000 \
  --seed 42
