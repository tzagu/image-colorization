#!/usr/bin/env python3
"""Prepare a small, category-balanced Places365 *smoke-test* subset.

Run on the LOCAL laptop, not on an HPC login node.
This mirror exposes only `train`, so the `validation` directory here is a
held-out *pilot* subset of that split, not the official Places365 validation.

Requirements: Python 3.10+, Pillow; HTTPS access to Hugging Face dataset viewer.
"""

import argparse
import hashlib
import io
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen

from PIL import Image, ImageOps

DATASET = "ljnlonoljpiljm/places365-256px"
API_ROOT = "https://datasets-server.huggingface.co"
SEED = 42
NUM_CATEGORIES = 8
TRAIN_PER_CATEGORY = 3
VAL_PER_CATEGORY = 1
WINDOW_SIZE = 100
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def get_json(endpoint, params):
    url = f"{API_ROOT}/{endpoint}?{urlencode(params)}"
    with urlopen(url, timeout=90) as response:
        return json.load(response)


def get_train_count():
    data = get_json("size", {"dataset": DATASET})
    for entry in data.get("size", {}).get("splits", []):
        if entry.get("config") == "default" and entry.get("split") == "train":
            return int(entry["num_rows"])
    raise RuntimeError("Could not find Places365 training split size")


def get_rows(offset):
    data = get_json("rows", {
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": WINDOW_SIZE,
    })
    if data.get("partial"):
        raise RuntimeError(f"Dataset viewer returned partial rows at offset {offset}")
    return data["rows"]


def download_image(src, destination):
    parsed = urlparse(src)
    if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co":
        raise ValueError(f"Unexpected image source host: {parsed.hostname!r}")
    with urlopen(src, timeout=60) as response:
        raw = response.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Downloaded image exceeds the 10 MiB safety limit")

    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if min(rgb.size) < 64:
            raise ValueError(f"Image dimensions are unexpectedly small: {rgb.size}")
        temp = destination.with_name("." + destination.name + ".tmp")
        rgb.save(temp, format="JPEG", quality=95)
        temp.replace(destination)
    return hashlib.sha256(raw).hexdigest()


def select_categories(nrows):
    """Pick windows widely spaced through this label-ordered mirror.

    Selection is *not* a statistically representative sample of all 365
    categories. Every selected category contributes the same number of images.
    """
    selected = []
    seen_labels = set()
    for i in range(NUM_CATEGORIES):
        midpoint = int(nrows * (i + 0.5) / NUM_CATEGORIES)
        start = max(0, min(midpoint - WINDOW_SIZE // 2, nrows - WINDOW_SIZE))
        entries = get_rows(start)
        label_counts = Counter(
            e["row"].get("label") for e in entries
            if isinstance(e.get("row", {}).get("label"), int)
            and isinstance(e["row"].get("image"), dict)
            and e["row"]["image"].get("src")
        )
        if not label_counts:
            raise RuntimeError(f"No labelled downloadable records at offset {start}")
        label, count = label_counts.most_common(1)[0]
        matching = [e for e in entries if e["row"].get("label") == label
                    and isinstance(e["row"].get("image"), dict)
                    and e["row"]["image"].get("src")]
        if count < TRAIN_PER_CATEGORY + VAL_PER_CATEGORY or label in seen_labels:
            raise RuntimeError(
                f"Could not select distinct category at offset {start}: "
                f"label={label}, candidates={count}. Please report this result."
            )
        seen_labels.add(label)
        rng = random.Random(SEED + start)
        choices = rng.sample(matching, TRAIN_PER_CATEGORY + VAL_PER_CATEGORY)
        selected.append((label, start, choices))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="An output directory outside your Git repository")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    nrows = get_train_count()
    print(f"Places365 mirror train rows: {nrows}", flush=True)
    categories = select_categories(nrows)

    manifest = {
        "dataset": DATASET,
        "source_split": "train",
        "mirror_train_rows": nrows,
        "created_on": date.today().isoformat(),
        "seed": SEED,
        "train_per_category": TRAIN_PER_CATEGORY,
        "pilot_validation_per_category": VAL_PER_CATEGORY,
        "sampling_note": (
            "Pilot only: 8 widely spaced label groups in the HF train mirror, "
            "3 train + 1 held-out validation image per group. The validation "
            "folder is NOT from the official Places365 validation split. "
            "Nearby records may be correlated. Not suitable for final reporting."
        ),
        "images": [],
    }

    for category_index, (label, start, choices) in enumerate(categories, 1):
        print(f"Category {category_index}/{NUM_CATEGORIES}: label={label} "
              f"(source window at row {start})", flush=True)
        for i, entry in enumerate(choices):
            split = "train" if i < TRAIN_PER_CATEGORY else "validation"
            folder = output / split
            folder.mkdir(parents=True, exist_ok=True)
            row_index = int(entry["row_idx"])
            filename = f"places_label{label:03d}_row{row_index:07d}.jpg"
            target = folder / filename
            checksum = download_image(entry["row"]["image"]["src"], target)
            manifest["images"].append({
                "split": split,
                "source_split": "train",
                "label": label,
                "row_idx": row_index,
                "file": str(target.relative_to(output)),
                "source_sha256": checksum,
            })
            print(f"  {split:10s} {filename}", flush=True)

    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done: 24 training + 8 pilot validation images, "
          f"8 categories; manifest: {path}", flush=True)


if __name__ == "__main__":
    main()
