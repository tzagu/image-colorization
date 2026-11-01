
# HPC Setup — Nibi

## Environment

- Provider: Digital Research Alliance of Canada
- Cluster: Nibi
- Operating system: Linux
- Authentication: SSH with Duo MFA
- Project: Image Colourization

## Connecting

```bash
ssh YOUR_ALLIANCE_USERNAME@nibi.alliancecan.ca
```

## Storage inspection

```bash
pwd
echo "$HOME"
echo "$SCRATCH"
diskusage_report
```

Storage conventions:
- HOME: Small persistent files and Python environments
- SCRATCH: Temporary datasets and training outputs
- PROJECT: Shared research storage; do not use without authorization

## Python environment

```bash
module load python
module load gcc arrow

source "$HOME/.virtualenvs/cv-data/bin/activate"
```

The `cv-data` environment was created using:

```bash
virtualenv --no-download "$HOME/.virtualenvs/cv-data"
```

Dependencies:

```bash
python -m pip install --no-index \
  huggingface_hub datasets pillow
```

Note: The Arrow module must be loaded before activating
the virtual environment.

## Dataset accessibility tests

- COCO 2017: JPEG samples downloaded and inspected successfully
- Places365: Samples downloaded; scene images and labels inspected
- ImageNet-1K: Samples downloaded and inspected successfully

Dataset provenance, permissions, and full-subset sampling
still require verification before production training.

## Known issues

- COCO official image server: HTTPS certificate mismatch from Nibi
- Hugging Face datasets: PyArrow module dependency
- ImageNet streaming: Python shutdown crash after saving samples

## Safety rules

- No credentials or tokens in source code
- No sensitive data on HPC storage
- No computational training on login nodes
- All training jobs submitted through Slurm
- Keep temporary datasets in personal scratch storage
- Do not modify shared project files
- Use cluster resources only for the authorized CV project

## Cleanup

Inspect storage before removing anything:

```bash
du -sh "$SCRATCH/cv-colourization"
diskusage_report
```

Delete only explicitly verified disposable files.



## GPU Training on Nibi

### Training environment

- Python: 3.11
- PyTorch: 2.14.1
- CUDA build: 13.2
- Virtual environment: `~/.virtualenvs/cv-train`
- GPU Slurm account: `def-dayem_gpu`

The training environment was created using:

    module load python
    virtualenv --no-download "$HOME/.virtualenvs/cv-train"
    source "$HOME/.virtualenvs/cv-train/bin/activate"
    python -m pip install --no-index --no-cache-dir \
        torch==2.14.1 pillow scikit-image

On subsequent SSH sessions, reload the Python module and
reactivate the existing environment. Do not recreate it.

### Code deployment

GitHub is managed exclusively from the local development machine.
No GitHub credentials or access tokens are stored on Nibi.

Source files are transferred with rsync:

    rsync -av --exclude='__pycache__/' src/ \
        aeon@nibi.alliancecan.ca:/scratch/aeon/cv-colourization/pilot001/src/

### Slurm GPU jobs

Pilot 001 used:
- Account: `def-dayem_gpu`
- GPU: `h100_1g.10gb:1`
- CPUs: 2
- Memory: 4 GiB
- Time limit: 10 minutes

From the pilot directory on Nibi:

    mkdir -p logs
    sbatch slurm/pilot001.sh

Check running or pending jobs:

    squeue -u "$USER"

Check completed jobs:

    sacct -j JOB_ID \
        --format=JobID,JobName,State,ExitCode,Elapsed

Inspect a job log:

    cat logs/pilot001-JOB_ID.out

### Troubleshooting

Slurm initially rejected our script because a blank line
appeared before `#!/bin/bash`.

The shebang must be the first line of the script.

We also observed that `squeue` no longer displayed the job after
completion. `sacct` successfully retrieved its final status.

### Resource safety

- Run GPU training through Slurm, never on login nodes.
- Keep temporary datasets and outputs in personal scratch storage.
- Do not modify the sponsor's shared project files.
- Keep credentials, datasets, and checkpoints out of GitHub.
- Inspect files and directories before cleanup.

