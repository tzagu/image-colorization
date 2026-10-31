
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

