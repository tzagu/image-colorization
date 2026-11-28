#!/bin/bash
#SBATCH --job-name=places-extract
#SBATCH --account=def-dayem_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/aeon/cv-colourization/final-places365/logs/extract-%j.out
#SBATCH --error=/scratch/aeon/cv-colourization/final-places365/logs/extract-%j.err

set -euo pipefail

module load python
module load gcc arrow/25.0.0
source "$HOME/.virtualenvs/cv-data/bin/activate"

cd "$SCRATCH/cv-colourization/final-places365"

python -u scripts/extract_places_parquet.py \
  --parquet-dir parquet \
  --output data \
  --seed 42
