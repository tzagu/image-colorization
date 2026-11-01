#!/usr/bin/env python3
"""Download a small, reproducible COCO 2017 colourization pilot dataset.

Run on your LOCAL development machine, not a cluster login node.
Requires Pillow. Uses the Hugging Face dataset viewer API; no HF token required.
"""

import argparse
import hashlib
import io
import json
import random
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen

from PIL import Image, ImageOps

DATASET = "finedet/coco2017"
API = "https://datasets-server.huggingface.co/rows"
SEED = 42
# Fixed windows for repeatable sampling. COCO's person category is 0.
SPLITS = {"train": (5000, 24), "validation": (500, 8)}
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def get_rows(split, offset, length=100):
    params = urlencode({
        "dataset": DATASET, "config": "default", "split": split,
        "offset": offset, "length": length,
    })
    with urlopen(f"{API}?{params}", timeout=120) as response:
        result = json.load(response)
    if result.get("partial"):
        raise RuntimeError(f"Dataset API returned partial rows for {split}")
    return result["rows"]


def save_image(image_url, destination):
    # Dataset responses are external input: fetch only HTTPS cached assets
    # from the expected dataset viewer host (not arbitrary record URLs).
    parsed = urlparse(image_url)
    if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co":
        raise ValueError("Unexpected image source host")
    with urlopen(image_url, timeout=60) as response:
        raw = response.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image is larger than the 10 MiB pilot limit")
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        tmp = destination.with_name("." + destination.name + ".tmp")
        rgb.save(tmp, format="JPEG", quality=95)
        tmp.replace(destination)
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory outside the Git repository for downloaded images")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset": DATASET,
        "source": "Hugging Face mirror of COCO 2017",
        "config": "default",
        "seed": SEED,
        "sampling_note": "Randomly selected within fixed 100-row windows; excludes images annotated with category 0 (person). This is only a smoke-test sample, not a representative scientific subset.",
        "created_on": str(date.today()),
        "images": [],
    }

    for split, (offset, count) in SPLITS.items():
        entries = get_rows(split, offset)
        candidates = [
            entry for entry in entries
            if 0 not in entry["row"].get("objects", {}).get("category", [])
            and isinstance(entry["row"].get("image"), dict)
            and entry["row"]["image"].get("src")
        ]
        if len(candidates) < count:
            raise RuntimeError(
                f"Only {len(candidates)} eligible {split} rows in the chosen window; "
                f"need {count}. Please report this before proceeding."
            )
        selected = random.Random(SEED + offset).sample(candidates, count)
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Preparing {count} {split} images from COCO {split} split...", flush=True)

        for i, entry in enumerate(selected, 1):
            row_index = entry["row_idx"]
            dest = folder / f"{split}_{row_index:06d}.jpg"
            checksum = save_image(entry["row"]["image"]["src"], dest)
            manifest["images"].append({
                "split": split,
                "row_idx": row_index,
                "file": str(dest.relative_to(output)),
                "source_sha256": checksum,
            })
            print(f"  {i:02d}/{count}: {dest.name}", flush=True)

    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done: 24 train + 8 validation images; manifest: {manifest_path}")


if __name__ == "__main__":
    main()
