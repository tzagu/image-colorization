#!/usr/bin/env python3
"""Build a balanced 8,000/1,000 ImageNet-1K colourization subset.

Run on the user's authenticated LOCAL laptop, outside the Git repository.
Requires: huggingface_hub, pyarrow, pillow.

Samples exactly 8 train and 1 official-validation images per ImageNet class.
Uses a bounded number of authenticated Parquet downloads and scans ONLY label
columns to select rows, then decodes only required row groups. Checkpoints
already-downloaded shards and already-written valid JPEGs on reruns.

Selection is deterministic within the downloaded shards (seed 42). It is NOT
uniform sampling from all ImageNet training images; document this limitation.
"""

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import get_token, hf_hub_download
from PIL import Image, ImageOps

REPO = "ILSVRC/imagenet-1k"
SHARD_TOTALS = {"train": 294, "validation": 14}
PER_CLASS = {"train": 8, "validation": 1}
CLASS_COUNT = 1000
SEED = 42


def filename_for(split, index):
    return f"data/{split}-{index:05d}-of-{SHARD_TOTALS[split]:05d}.parquet"


def download_shard(split, index, cache_dir, token):
    name = filename_for(split, index)
    path = cache_dir / name
    if path.exists():
        print(f"  Using local {name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return path
    print(f"  Downloading {name}...", flush=True)
    result = hf_hub_download(
        repo_id=REPO, repo_type="dataset", filename=name,
        local_dir=cache_dir, token=token,
    )
    return Path(result)


def index_shard(path, shard_index, pools):
    pf = pq.ParquetFile(path)
    if "label" not in pf.schema_arrow.names or "image" not in pf.schema_arrow.names:
        raise RuntimeError(f"Unexpected Parquet schema in {path}")
    count = 0
    # Don't decode image data for the category-coverage pass.
    for batch in pf.iter_batches(batch_size=8192, columns=["label"]):
        for label in batch.column(0).to_pylist():
            if not isinstance(label, int) or not 0 <= label < CLASS_COUNT:
                raise RuntimeError(f"Bad ImageNet class: {label!r} in {path}")
            pools[label].append((shard_index, count))
            count += 1
    print(f"  Indexed {count:,} rows in {path.name}", flush=True)


def missing_classes(pools, need):
    return [label for label in range(CLASS_COUNT) if len(pools[label]) < need]


def scan_split(split, cache, token, initial, maximum):
    pools = defaultdict(list)
    paths = {}
    need = PER_CLASS[split]
    for index in range(maximum):
        path = download_shard(split, index, cache, token)
        paths[index] = path
        index_shard(path, index, pools)
        missing = missing_classes(pools, need)
        print(f"  {split}: {index + 1} shards; {CLASS_COUNT-len(missing)}/{CLASS_COUNT} classes"
              f" have >= {need} image(s); missing={len(missing)}", flush=True)
        if index + 1 >= initial and not missing:
            return pools, paths
    deficits = {str(label): need - len(pools[label]) for label in missing}
    raise RuntimeError(
        f"Insufficient {split} class coverage after {maximum} shards: {len(deficits)} "
        f"classes short (first 15: {list(deficits.items())[:15]}). "
        "No output subset was declared complete. Raise the shard limit if appropriate."
    )


def choose(pools, split):
    chosen = {}
    for label in range(CLASS_COUNT):
        # Category-local seed avoids changing categories selected in earlier runs.
        rng = random.Random(SEED * 1009 + label + (0 if split == "train" else 100000))
        rows = sorted(pools[label])
        selected = rng.sample(rows, PER_CLASS[split])
        for shard, row_index in selected:
            name = f"imagenet_label{label:04d}_{split}_shard{shard:03d}_row{row_index:05d}.jpg"
            chosen[(shard, row_index)] = {"split": split, "label": label,
                "shard": shard, "row": row_index, "file": f"{split}/{name}"}
    assert len(chosen) == CLASS_COUNT * PER_CLASS[split]
    return chosen


def jpeg_from_record(image_record, destination):
    if not isinstance(image_record, dict) or not image_record.get("bytes"):
        raise RuntimeError(f"Missing embedded image bytes for {destination}")
    with Image.open(io.BytesIO(image_record["bytes"])) as image:
        image.load()
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if min(rgb.size) < 64:
            print(
                f"Warning: low-resolution source {rgb.size} for {destination.name}; retaining it",
                flush=True,
            )
        tmp = destination.with_name("." + destination.name + ".tmp")
        rgb.save(tmp, format="JPEG", quality=95)
        tmp.replace(destination)


def checked_hash(path):
    with Image.open(path) as image:
        image.verify()
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_split(split, selection, paths, output):
    grouped = defaultdict(dict)
    for (shard, row), record in selection.items():
        grouped[shard][row] = record
    saved, reused = 0, 0
    for shard in sorted(grouped):
        pf = pq.ParquetFile(paths[shard])
        targets = grouped[shard]
        offset = 0
        for group_index in range(pf.num_row_groups):
            length = pf.metadata.row_group(group_index).num_rows
            selected_rows = [r for r in range(offset, offset + length) if r in targets]
            if selected_rows:
                # Only decompress image payloads in row groups containing chosen images.
                table = pf.read_row_group(group_index, columns=["image", "label"])
                payloads = table.column("image")
                labels = table.column("label")
                for row in selected_rows:
                    record = targets[row]
                    relative = row - offset
                    actual_label = labels[relative].as_py()
                    if actual_label != record["label"]:
                        raise RuntimeError(f"Label mismatch in {split} shard={shard} row={row}")
                    dest = output / record["file"]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        try:
                            record["sha256"] = checked_hash(dest)
                            reused += 1
                            continue
                        except Exception:
                            raise RuntimeError(f"Invalid existing image: {dest}; please inspect")
                    jpeg_from_record(payloads[relative].as_py(), dest)
                    record["sha256"] = checked_hash(dest)
                    saved += 1
            offset += length
        if offset != pf.metadata.num_rows:
            raise RuntimeError(f"Unexpected row count while extracting {paths[shard]}")
        print(f"  {split}: processed shard {shard}; saved={saved}, reused={reused}", flush=True)
    return saved, reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
        default=Path.home() / "cv-dataset-check/imagenet-shards",
        help="Authenticated Parquet shard cache outside Git")
    parser.add_argument("--output", type=Path,
        default=Path.home() / "cv-dataset-check/imagenet-final/data",
        help="Destination containing train/ validation/ and selection_manifest.json")
    parser.add_argument("--initial-train-shards", type=int, default=5)
    parser.add_argument("--initial-validation-shards", type=int, default=3)
    parser.add_argument("--max-train-shards", type=int, default=10)
    parser.add_argument("--max-validation-shards", type=int, default=6)
    args = parser.parse_args()
    for split, initial, maximum in (
        ("train", args.initial_train_shards, args.max_train_shards),
        ("validation", args.initial_validation_shards, args.max_validation_shards),
    ):
        if not 1 <= initial <= maximum <= SHARD_TOTALS[split]:
            parser.error(f"Invalid {split} shard limits: initial={initial}, max={maximum}")
    cache = args.cache.expanduser().resolve()
    output = args.output.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    token = get_token()
    if not token:
        raise SystemExit("ImageNet requires accepted access terms and local HF login")

    print("ImageNet class-balanced selection; train=8000, official validation=1000", flush=True)
    all_selections = {}
    used_shards = {}
    for split, initial, maximum in (
        ("train", args.initial_train_shards, args.max_train_shards),
        ("validation", args.initial_validation_shards, args.max_validation_shards),
    ):
        pools, paths = scan_split(split, cache, token, initial, maximum)
        all_selections[split] = choose(pools, split)
        used_shards[split] = paths

    # The identical deterministic selection can be rerun and will reuse valid files.
    for split in ("train", "validation"):
        saved, reused = extract_split(split, all_selections[split], used_shards[split], output)
        print(f"{split}: saved {saved}, reused {reused}", flush=True)

    records = [record for split in ("train", "validation")
               for _, record in sorted(all_selections[split].items())]
    if len(records) != 9000 or any("sha256" not in r for r in records):
        raise RuntimeError("Extraction incomplete; refusing to publish manifest")
    manifest = {
        "dataset": REPO, "seed": SEED,
        "selection": "8/train + 1/official-validation per each of 1000 classes; "
                     "random within first downloaded shards (not uniform over entire dataset)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {"train": 8000, "validation": 1000},
        "classes": CLASS_COUNT,
        "source_shards": {split: [filename_for(split, i) for i in sorted(paths)]
                          for split, paths in used_shards.items()},
        "images": records,
    }
    target = output / "selection_manifest.json"
    temp = output / ".selection_manifest.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)
    print(f"SUCCESS: 8000 train + 1000 official validation across all 1000 classes; manifest: {target}", flush=True)


if __name__ == "__main__":
    main()
