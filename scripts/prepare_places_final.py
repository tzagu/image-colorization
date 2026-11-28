#!/usr/bin/env python3
"""Select and download 8,000/1,000 class-balanced Places365 images.

Source: ljnlonoljpiljm/places365-256px, which exposes only a train split.
Validation here means an internally held-out sample of that *train* split,
not the official Places365 validation set. Never report it otherwise.

Run on a scheduled Nibi CPU compute node, not the cluster login node.
Only Pillow and Python standard library are required.
"""

import argparse
import hashlib
import io
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen

from PIL import Image, ImageOps

DATASET = "ljnlonoljpiljm/places365-256px"
HOST = "datasets-server.huggingface.co"
BASE = f"https://{HOST}"
SEED = 42
CLASSES = 365
TRAIN_COUNT = 8000
VALIDATION_COUNT = 1000
WINDOW_LENGTH = 70
OFFSETS = (-900, 0, 900, -450, 450, -1500, 1500, -200, 200)
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def fetch_json(endpoint, params):
    url = f"{BASE}/{endpoint}?{urlencode(params)}"
    for attempt in range(5):
        try:
            with urlopen(url, timeout=90) as res:
                return json.load(res)
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2 ** attempt + 1)
    raise RuntimeError("Metadata retry loop exhausted")


def rows(offset, length=WINDOW_LENGTH):
    result = fetch_json("rows", {
        "dataset": DATASET, "config": "default", "split": "train",
        "offset": offset, "length": length,
    })
    if result.get("partial"):
        raise RuntimeError(f"Partial dataset response at offset {offset}")
    return result["rows"]


def sample_label(position):
    record = rows(position, 1)[0]
    label = record["row"].get("label")
    if not isinstance(label, int):
        raise RuntimeError(f"Missing label at row {position}")
    return label


def locate_label(label, total):
    """Fast estimate, then guaranteed binary-search fallback for sorted labels."""
    average = total / CLASSES
    position = min(total - 1, max(0, int((label + .5) * average)))
    seen = set()
    for _ in range(6):
        actual = sample_label(position)
        if actual == label:
            return position
        if position in seen:
            break
        seen.add(position)
        position = max(0, min(total - 1, position + int((label - actual) * average)))

    low, high = 0, total
    while low < high:
        mid = (low + high) // 2
        if sample_label(mid) < label:
            low = mid + 1
        else:
            high = mid
    if low >= total or sample_label(low) != label:
        raise RuntimeError(f"Category {label} could not be located")
    return low


def candidates_for_label(label, total):
    anchor = locate_label(label, total)
    windows = []
    seen = set()
    for displacement in OFFSETS:
        start = max(0, min(total - WINDOW_LENGTH, anchor + displacement - WINDOW_LENGTH // 2))
        if start in seen:
            continue
        seen.add(start)
        pool = []
        for entry in rows(start):
            record = entry.get("row") or {}
            image = record.get("image") or {}
            index = entry.get("row_idx")
            if record.get("label") == label and isinstance(index, int) and isinstance(image, dict):
                url = image.get("src")
                if url and urlparse(url).scheme == "https" and urlparse(url).hostname == HOST:
                    pool.append({"label": label, "row_idx": index, "src": url})
        if pool:
            windows.append(pool)
        if len(windows) >= 3 and len({r['row_idx'] for w in windows for r in w}) >= 35:
            break
    if len(windows) < 3:
        raise RuntimeError(f"Category {label}: only {len(windows)} usable sampling windows; stopping")
    return windows[:3]


def allocate(total, nclasses, rng):
    base, extra = divmod(total, nclasses)
    boosted = set(rng.sample(range(nclasses), extra))
    return {i: base + int(i in boosted) for i in range(nclasses)}


def choose_rows(windows, count, label):
    rng = random.Random(SEED + label * 1009)
    buckets = [[*window] for window in windows]
    for bucket in buckets:
        rng.shuffle(bucket)
    choices = []
    used = set()
    while len(choices) < count:
        added = 0
        for bucket in buckets:
            while bucket and bucket[-1]["row_idx"] in used:
                bucket.pop()
            if bucket and len(choices) < count:
                record = bucket.pop()
                choices.append(record)
                used.add(record["row_idx"])
                added += 1
        if not added:
            raise RuntimeError(f"Category {label}: only {len(choices)} distinct downloadable images")
    rng.shuffle(choices)
    return choices


def image_download(task):
    record, split, output = task
    row_id = record["row_idx"]
    name = f"places_label{record['label']:03d}_row{row_id:07d}.jpg"
    path = output / split / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with Image.open(path) as image:
            image.verify()
        return {"split": split, "source_split": "train", "label": record["label"],
                "row_idx": row_id, "file": str(path.relative_to(output)),
                "saved_jpeg_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reused": True}

    url = record["src"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != HOST:
        raise ValueError(f"Unexpected image source host: {parsed.hostname!r}")
    for attempt in range(5):
        try:
            with urlopen(url, timeout=90) as response:
                final_url = urlparse(response.geturl())
                if final_url.scheme != "https" or final_url.hostname != HOST:
                    raise RuntimeError("Unexpected image redirect")
                raw = response.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("Image exceeds 10 MiB safety limit")
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                if min(rgb.size) < 64:
                    raise ValueError(f"Image unexpectedly small: {rgb.size}")
                temp = path.with_name("." + path.name + ".tmp")
                rgb.save(temp, format="JPEG", quality=95)
                temp.replace(path)
            return {"split": split, "source_split": "train", "label": record["label"],
                    "row_idx": row_id, "file": str(path.relative_to(output)),
                    "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "saved_jpeg_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2 ** attempt + 1)
    raise RuntimeError(f"Image download failed: {name}")


def write_manifest(path, manifest):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be between 1 and 4 to limit API load")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "selection_manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["dataset"] != DATASET or manifest["seed"] != SEED:
            raise RuntimeError("Existing manifest belongs to a different selection")
    else:
        manifest = {
            "dataset": DATASET, "source_split": "train",
            "validation_source_split": "train", "validation_is_official": False,
            "seed": SEED, "train_target": TRAIN_COUNT,
            "validation_target": VALIDATION_COUNT, "classes_target": CLASSES,
            "sampling_method": "three separated 70-row windows per sorted label; seeded, disjoint per-class selection",
            "sampling_limitations": "Class-balanced, but not uniform over all images; holdout is from source train split and may share collection biases with training",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "completed_labels": [], "images": [], "complete": False,
        }
    complete = set(manifest["completed_labels"])
    train_targets = allocate(TRAIN_COUNT, CLASSES, random.Random(SEED))
    val_targets = allocate(VALIDATION_COUNT, CLASSES, random.Random(SEED + 1))

    info = fetch_json("size", {"dataset": DATASET})
    splits = info["size"]["splits"]
    total = next(int(s["num_rows"]) for s in splits
                 if s.get("config") == "default" and s.get("split") == "train")
    manifest["source_train_rows"] = total
    print(f"Places365 source: {total:,} rows, targeting {TRAIN_COUNT:,} train and {VALIDATION_COUNT:,} held-out", flush=True)

    for label in range(CLASSES):
        if label in complete:
            continue
        windows = candidates_for_label(label, total)
        chosen = choose_rows(windows, train_targets[label] + val_targets[label], label)
        rng = random.Random(SEED + 400003 + label)
        rng.shuffle(chosen)
        tasks = ([(record, "train", output) for record in chosen[:train_targets[label]]] +
                 [(record, "validation", output) for record in chosen[train_targets[label]:]])

        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(image_download, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())
        # Per-label transactional commit: completed labels are never written halfway.
        manifest["images"].extend(sorted(results, key=lambda r: (r["split"], r["row_idx"])))
        manifest["completed_labels"].append(label)
        write_manifest(manifest_path, manifest)
        if label % 10 == 0 or label == CLASSES - 1:
            print(f"Finished category {label:03d}/364; {len(manifest['images']):,} images saved", flush=True)

    counts = Counter(row["split"] for row in manifest["images"])
    observed = {split: {row["label"] for row in manifest["images"] if row["split"] == split}
                for split in ("train", "validation")}
    unique = {(row["source_split"], row["row_idx"]) for row in manifest["images"]}
    if (counts["train"] != TRAIN_COUNT or counts["validation"] != VALIDATION_COUNT or
            any(len(observed[k]) != CLASSES for k in observed) or len(unique) != TRAIN_COUNT + VALIDATION_COUNT):
        raise RuntimeError(f"Final validation FAILED: counts={counts}, label coverage={[len(x) for x in observed.values()]}, distinct={len(unique)}")
    manifest["complete"] = True
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["observed_label_coverage"] = {k: len(v) for k, v in observed.items()}
    write_manifest(manifest_path, manifest)
    print("SUCCESS: exactly 8,000 training + 1,000 held-out validation images; all 365 labels in each split", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
