#!/bin/bash
#SBATCH --job-name=places365-select
#SBATCH --account=def-dayem_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/aeon/cv-colourization/final-places365/logs/prepare-%j.out
#SBATCH --error=/scratch/aeon/cv-colourization/final-places365/logs/prepare-%j.err
set -euo pipefail
cd "$SCRATCH/cv-colourization/final-places365"
module load python
source "$HOME/.virtualenvs/cv-data/bin/activate"
python -u scripts/prepare_places_final.py --output data --workers 4
