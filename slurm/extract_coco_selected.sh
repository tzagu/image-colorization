#!/bin/bash
#SBATCH --job-name=coco-extract
#SBATCH --account=def-dayem_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --output=logs/coco-extract-%j.out

set -euo pipefail

module load python
WORK="$SCRATCH/cv-colourization/final-coco"
cd "$WORK"

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
python "$WORK/scripts/extract_coco_selected.py" --root "$WORK"
