#!/bin/bash
#SBATCH --job-name=ddc-val128-export
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --time=00:30:00
#SBATCH --output=ddcolor-eval-%j.out
set -euo pipefail
module load python gcc opencv/4.14.0
source "$HOME/.virtualenvs/ddcolor/bin/activate"
ROOT="$SCRATCH/cv-colourization/ddcolor-reference"
DATA="$SCRATCH/cv-colourization/ddcolor-data-coco50k-v1"
export PYTHONPATH="$DATA:$ROOT/source/DDColor${PYTHONPATH:+:$PYTHONPATH}"
cd "$DATA"
srun python -u export_ddcolor_val128.py \
  --ddcolor-root "$ROOT" \
  --data-root "$DATA" \
  --out "$ROOT/outputs/ddcolor-val128-paired-256" \
  --size 256
