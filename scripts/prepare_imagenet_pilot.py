#!/usr/bin/env python3
"""Prepare a 32-image, class-balanced ImageNet-1K COLOURIZATION smoke test.

Run on the LOCAL development laptop, not on an HPC login node.

Requirements: Pillow, huggingface_hub, approved access to ILSVRC/imagenet-1k
with an active local Hugging Face login.

Creates exactly 24 train images (3 per class) and 8 official validation
images (1 per class), from 8 labels present in both dataset splits.
The selected images and selection metadata stay outside your Git repo.
"""

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from huggingface_hub import get_token
from PIL import Image, ImageOps

DATASET = "ILSVRC/imagenet-1k"
CONFIG = "default"
API_HOST = "datasets-server.huggingface.co"
API_ROOT = f"https://{API_HOST}"
SEED = 42
CLASSES = 8
TRAIN_PER_CLASS = 3
VALIDATION_PER_CLASS = 1
WINDOW_SIZE = 100
INITIAL_WINDOWS = {"train": 10, "validation": 6}
MAX_WINDOWS = {"train": 16, "validation": 10}
IMAGE_LIMIT_BYTES = 15 * 1024 * 1024


def api_json(endpoint: str, params: dict, token: str):
    """Fetch metadata with a *bounded* retry for transient server errors."""
    url = f"{API_ROOT}/{endpoint}?{urlencode(params)}"
    req = Request(url, headers={"Authorization": f"Bearer {token}"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in (500, 502, 503, 504) or attempt == 2:
                raise
            print(
                f"  HF {endpoint} metadata returned HTTP {exc.code}; "
                f"retry {attempt + 1}/2 in {attempt + 2}s...",
                flush=True,
            )
            sleep(attempt + 2)
        except (URLError, TimeoutError) as exc:
            if attempt == 2:
                raise
            print(
                f"  HF {endpoint} connection interrupted ({type(exc).__name__}); "
                f"retry {attempt + 1}/2 in {attempt + 2}s...",
                flush=True,
            )
            sleep(attempt + 2)
    raise RuntimeError("Unreachable: metadata retry loop exhausted")


def split_sizes(token: str) -> dict:
    payload = api_json("size", {"dataset": DATASET}, token)
    splits = payload.get("size", {}).get("splits", [])
    sizes = {
        item["split"]: int(item["num_rows"])
        for item in splits
        if item.get("config") == CONFIG and item.get("split") in {"train", "validation"}
    }
    if not {"train", "validation"}.issubset(sizes):
        raise RuntimeError(f"Unable to read ImageNet train/validation sizes from /size: {sizes}")
    return sizes


def fetch_window(split: str, start: int, token: str) -> list:
    data = api_json("rows", {
        "dataset": DATASET,
        "config": CONFIG,
        "split": split,
        "offset": start,
        "length": WINDOW_SIZE,
    }, token)
    if data.get("partial"):
        raise RuntimeError(f"Dataset viewer returned partial results for {split} at {start}")
    return data.get("rows", [])


def sample_records(token: str, sizes: dict) -> dict:
    """Select windows across each original split, then intersect labels."""
    rng = random.Random(SEED)
    windows = {}
    pools = {"train": defaultdict(list), "validation": defaultdict(list)}
    seen = {"train": set(), "validation": set()}

    for split in ("train", "validation"):
        # This is a pipeline smoke test, not the final representative sample.
        # Nearby early windows have already worked for this gated dataset;
        # random, high-offset metadata requests previously returned HTTP 502.
        window_count = sizes[split] // WINDOW_SIZE
        if window_count < MAX_WINDOWS[split]:
            raise RuntimeError(f"Dataset {split} split too small for requested sample")
        windows[split] = list(range(MAX_WINDOWS[split]))

    def scan(split: str, count: int):
        scanned = len(seen[split])
        failures = 0
        successful = 0
        for index in windows[split][scanned:scanned + count]:
            seen[split].add(index)
            try:
                records = fetch_window(split, index * WINDOW_SIZE, token)
            except HTTPError as exc:
                if exc.code not in (500, 502, 503, 504):
                    raise
                failures += 1
                print(f"  Skipping {split} window at offset {index*WINDOW_SIZE}: HTTP {exc.code}", flush=True)
                if failures >= 2:
                    raise RuntimeError(
                        f"Hugging Face returned repeated server errors for {split}; "
                        "stop and inspect the service before trying again."
                    ) from exc
                continue
            successful += 1
            for entry in records:
                row = entry.get("row") or {}
                label = row.get("label")
                image = row.get("image") or {}
                row_idx = entry.get("row_idx")
                if isinstance(label, int) and isinstance(row_idx, int) and isinstance(image, dict) and image.get("src"):
                    pools[split][label].append({"label": label, "row_idx": row_idx, "src": image["src"]})
        print(
            f"  {split}: {len(seen[split])} windows attempted, "
            f"{sum(len(rows) for rows in pools[split].values())} usable records",
            flush=True,
        )

    def eligible_labels():
        return sorted(
            set(pools["train"]).intersection(pools["validation"])
            .intersection(label for label, rows in pools["train"].items() if len(rows) >= TRAIN_PER_CLASS)
        )

    print("Scanning a bounded set of nearby ImageNet rows for shared class labels...", flush=True)
    for split in ("train", "validation"):
        scan(split, INITIAL_WINDOWS[split])
    labels = eligible_labels()

    while len(labels) < CLASSES:
        available = {
            split: MAX_WINDOWS[split] - len(seen[split])
            for split in ("train", "validation")
        }
        if available["train"] == 0 and available["validation"] == 0:
            raise RuntimeError(
                f"Found only {len(labels)} shared classes with enough images after bounded sampling. "
                "Do not silently reduce diversity; inspect API availability and sampling logic."
            )
        print(f"Only {len(labels)} eligible labels; expanding metadata scan...", flush=True)
        for split, step in (("train", 4), ("validation", 3)):
            if available[split]:
                scan(split, min(step, available[split]))
        labels = eligible_labels()

    chosen_labels = rng.sample(labels, CLASSES)
    selections = {"train": [], "validation": []}
    for label in chosen_labels:
        selections["train"].extend(rng.sample(pools["train"][label], TRAIN_PER_CLASS))
        selections["validation"].extend(rng.sample(pools["validation"][label], VALIDATION_PER_CLASS))
    assert len(selections["train"]) == 24 and len(selections["validation"]) == 8
    assert len(set((split, record["row_idx"]) for split, items in selections.items() for record in items)) == 32
    return {
        "records": selections,
        "classes": chosen_labels,
        "windows_scanned": {split: len(indices) for split, indices in seen.items()},
        "eligible_classes": len(labels),
    }


def download_image(url: str, path: Path) -> str:
    # Never send the HF access token to a URL extracted from dataset metadata.
    # Only allow the expected HTTPS cached-assets service (no redirects allowed
    # to unrelated hosts; urlopen's default redirect behavior is avoided below).
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != API_HOST:
        raise ValueError(f"Unexpected image host: {parsed.hostname!r}")

    # Cached-assets URLs on datasets-server ordinarily work without credentials.
    # Don't attach a bearer token to image URLs, even if access fails.
    with urlopen(url, timeout=90) as response:
        final_url = response.geturl()
        final = urlparse(final_url)
        if final.scheme != "https" or final.hostname != API_HOST:
            raise ValueError("Image request redirected outside the trusted host")
        raw = response.read(IMAGE_LIMIT_BYTES + 1)
    if len(raw) > IMAGE_LIMIT_BYTES:
        raise ValueError(f"Image exceeds {IMAGE_LIMIT_BYTES} bytes: {path.name}")

    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if min(rgb.size) < 64:
            raise ValueError(f"Image unexpectedly small: {rgb.size}")
        tmp = path.with_name("." + path.name + ".tmp")
        rgb.save(tmp, format="JPEG", quality=95)
        tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Local output directory outside Git")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    token = get_token()
    if not token:
        raise SystemExit("No local Hugging Face token found. Run: hf auth login")

    sizes = split_sizes(token)
    print(f"ImageNet rows: train={sizes['train']:,}, validation={sizes['validation']:,}", flush=True)
    selected = sample_records(token, sizes)
    print(f"Selected labels: {sorted(selected['classes'])} "
          f"({selected['eligible_classes']} eligible labels found)", flush=True)

    # Manifest never stores access tokens or expiring signed asset URLs.
    manifest = {
        "dataset": DATASET,
        "config": CONFIG,
        "created_on": date.today().isoformat(),
        "seed": SEED,
        "purpose": "Colourization training pipeline smoke test only; not a final scientific sample",
        "sampling_note": (
            "Select 8 shared classes from bounded, early 100-row windows "
            "of the official train and validation splits; 3 train and 1 "
            "validation image per class. Not fully representative of all 1000 categories."
        ),
        "split_sizes": sizes,
        "windows_scanned": selected["windows_scanned"],
        "labels": sorted(selected["classes"]),
        "images": [],
    }
    for split in ("train", "validation"):
        directory = output / split
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {len(selected['records'][split])} {split} images...", flush=True)
        for index, record in enumerate(selected["records"][split], 1):
            label, row_idx = record["label"], record["row_idx"]
            filename = f"imagenet_label{label:04d}_row{row_idx:07d}.jpg"
            dest = directory / filename
            # Refuse accidental replacement on rerun; unchanged dataset can be reused.
            if dest.exists():
                with Image.open(dest) as image:
                    image.verify()
                checksum = None  # Already saved from a previous run.
                print(f"  {index:02d}: already exists: {filename}", flush=True)
            else:
                checksum = download_image(record["src"], dest)
                print(f"  {index:02d}: {filename}", flush=True)
            manifest["images"].append({
                "split": split,
                "source_split": split,
                "label": label,
                "row_idx": row_idx,
                "file": str(dest.relative_to(output)),
                "source_sha256": checksum,
                "saved_jpeg_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            })

    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done: 24 train + 8 validation images across 8 ImageNet labels; manifest: {path}", flush=True)


if __name__ == "__main__":
    main()
