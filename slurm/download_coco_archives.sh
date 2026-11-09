#!/bin/bash
#SBATCH --job-name=coco-download
#SBATCH --account=def-dayem_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --output=logs/coco-download-%j.out

set -euo pipefail

WORK="$SCRATCH/cv-colourization/final-coco"
cd "$WORK"
mkdir -p downloads logs

echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
date -Is

# These two SHA256 checksums are published by the COCO mirror.
TRAIN_SHA="69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929"
VAL_SHA="4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"

fetch() {
    local filename="$1" url="$2" expected_sha="${3:-}"
    local target="downloads/$filename"

    if [[ -f "$target" ]]; then
        if [[ -n "$expected_sha" ]]; then
            if printf '%s  %s\n' "$expected_sha" "$target" | sha256sum --status -c -; then
                echo "Already verified: $filename"
                return
            fi
        elif unzip -tqq "$target" >/dev/null 2>&1; then
            echo "Already verified ZIP: $filename"
            return
        fi
        echo "Incomplete/unverified existing file; attempting HTTP resume: $filename"
    fi

    echo "Downloading $filename"
    curl --fail --location --show-error --silent \
      --retry 4 --retry-delay 15 --retry-all-errors \
      --connect-timeout 30 --continue-at - \
      --output "$target" "$url"

    if [[ -n "$expected_sha" ]]; then
        printf '%s  %s\n' "$expected_sha" "$target" | sha256sum -c -
    else
        unzip -tqq "$target" >/dev/null
        echo "ZIP integrity test passed: $filename"
    fi
    echo "Verified: $filename"
}

# Download smaller archives first, then the main training archive.
fetch "val2017.zip" \
  "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/5200d2cffae8121713bec767b4693bdafc0eeb0b/val2017.zip" \
  "$VAL_SHA"

fetch "stuffthingmaps_trainval2017.zip" \
  "https://huggingface.co/datasets/JPShi/COCO-Stuff/resolve/main/stuffthingmaps_trainval2017.zip"

fetch "train2017.zip" \
  "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/5200d2cffae8121713bec767b4693bdafc0eeb0b/train2017.zip" \
  "$TRAIN_SHA"

echo "All three COCO archives downloaded and verified."
ls -lh downloads/*.zip
date -Is
