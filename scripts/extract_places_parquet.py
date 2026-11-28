#!/usr/bin/env python3
"""Select and extract balanced Places365 images from downloaded Parquet shards.

Reads image labels first, then reads only selected Parquet row groups.
The source mirror exposes a train split only. Our validation is disjoint,
held out from that train split, and NOT official Places365 validation.

Run as a scheduled CPU job on Nibi; do not run on a login node.
Requires numpy, Pillow and the cluster's Arrow module (pyarrow).
"""

import argparse
import bisect
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DATASET = "ljnlonoljpiljm/places365-256px"
N_CLASSES = 365
N_TRAIN = 8000
N_VAL = 1000
SEED = 42


def quotas(total, rng):
    """Even allocation with randomly distributed remainder (seeded)."""
    result = np.full(N_CLASSES, total // N_CLASSES, dtype=np.int32)
    remainder = total % N_CLASSES
    if remainder:
        result[rng.permutation(N_CLASSES)[:remainder]] += 1
    return result


def choose_rows(labels, seed):
    """Return sorted (global_row, label, split) choices; no image payload read."""
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Missing label column")
    if np.any(labels < 0) or np.any(labels >= N_CLASSES):
        raise ValueError("Found label outside expected 0..364 range")

    counts = np.bincount(labels, minlength=N_CLASSES)
    if len(counts) != N_CLASSES or np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Missing Places365 categories: {missing}")

    rng = np.random.default_rng(seed)
    train_quota = quotas(N_TRAIN, rng)
    val_quota = quotas(N_VAL, rng)
    required = train_quota + val_quota
    short = np.where(counts < required)[0]
    if len(short):
        raise ValueError(f"Not enough rows in categories: {short.tolist()}")

    # Stable sort yields each category's source indices contiguously.
    ordered_indices = np.argsort(labels, kind="stable")
    category_offsets = np.concatenate(([0], np.cumsum(counts)))
    result = []
    for label in range(N_CLASSES):
        candidates = ordered_indices[category_offsets[label]:category_offsets[label + 1]]
        picked = rng.choice(candidates, size=int(required[label]), replace=False)
        for row in picked[:train_quota[label]]:
            result.append((int(row), label, "train"))
        for row in picked[train_quota[label]:]:
            result.append((int(row), label, "validation"))
    result.sort()

    if len(result) != N_TRAIN + N_VAL or len({r[0] for r in result}) != len(result):
        raise AssertionError("Selection totals or uniqueness violated")
    for split, n in (("train", N_TRAIN), ("validation", N_VAL)):
        selected = [r for r in result if r[2] == split]
        if len(selected) != n or len({r[1] for r in selected}) != N_CLASSES:
            raise AssertionError(f"Incorrect count or missing category in {split}")
    return result, train_quota, val_quota


def is_valid_jpeg(path):
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            if img.format != "JPEG":
                return False
            img.verify()
        return True
    except (OSError, ValueError):
        return False


def save_jpeg(raw, path):
    if not isinstance(raw, bytes) or not raw:
        raise ValueError(f"Missing image bytes for {path.name}")
    temp = path.with_name("." + path.name + ".tmp")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            if min(rgb.size) < 64:
                raise ValueError(f"Image is unexpectedly small: {rgb.size}")
            rgb.save(temp, format="JPEG", quality=95)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, default=Path("parquet"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    import pyarrow.parquet as pq  # Requires: module load gcc arrow/25.0.0

    files = sorted(args.parquet_dir.rglob("*.parquet"))
    if len(files) != 39:
        raise RuntimeError(f"Expected 39 Places365 Parquet shards, found {len(files)}")
    args.output.mkdir(parents=True, exist_ok=True)

    print("Reading only label columns from 39 shards...", flush=True)
    metadata = []
    label_arrays = []
    shard_offsets = [0]
    for path in files:
        pf = pq.ParquetFile(path)
        if not {"image", "label"}.issubset(pf.schema_arrow.names):
            raise RuntimeError(f"Unexpected Parquet schema: {path}")
        labels = pf.read(columns=["label"]).column("label").to_numpy(zero_copy_only=False)
        rows = pf.metadata.num_rows
        if len(labels) != rows:
            raise RuntimeError(f"Row count mismatch: {path}")
        label_arrays.append(np.asarray(labels, dtype=np.int32))
        metadata.append({"file": str(path), "rows": rows})
        shard_offsets.append(shard_offsets[-1] + rows)

    labels = np.concatenate(label_arrays)
    del label_arrays
    print(f"Source rows: {len(labels):,}; selecting seeded class-balanced subset...", flush=True)
    if len(labels) != 1803460:
        raise RuntimeError(f"Unexpected total row count: {len(labels)}")

    selected, train_quota, val_quota = choose_rows(labels, args.seed)
    del labels
    print(f"Selected {N_TRAIN:,} train and {N_VAL:,} disjoint held-out validation rows", flush=True)

    plans = []
    work_by_shard = defaultdict(list)
    for global_row, label, split in selected:
        shard_idx = bisect.bisect_right(shard_offsets, global_row) - 1
        local_row = global_row - shard_offsets[shard_idx]
        filename = f"places_label{label:03d}_row{global_row:07d}.jpg"
        relative = Path(split) / filename
        record = {
            "split": split,
            "label": label,
            "source_split": "train",
            "source_global_row": global_row,
            "source_parquet": files[shard_idx].name,
            "file": str(relative),
        }
        plans.append(record)
        work_by_shard[shard_idx].append((local_row, record))

    # Prevent mixing outputs from a different selection/run.
    planned_files = {str(Path(r["file"])) for r in plans}
    for split in ("train", "validation"):
        (args.output / split).mkdir(exist_ok=True)
        extras = [p.name for p in (args.output / split).glob("*.jpg")
                  if str(Path(split) / p.name) not in planned_files]
        if extras:
            raise RuntimeError(f"Unexpected existing images in {split}: {extras[:3]}. "
                               "Use a fresh output folder; do not delete existing data automatically.")

    reused = 0
    completed = 0
    for shard_idx in sorted(work_by_shard):
        path = files[shard_idx]
        pf = pq.ParquetFile(path)
        rg_offsets = [0]
        for g in range(pf.num_row_groups):
            rg_offsets.append(rg_offsets[-1] + pf.metadata.row_group(g).num_rows)
        by_group = defaultdict(list)
        for local_row, record in work_by_shard[shard_idx]:
            dest = args.output / record["file"]
            if is_valid_jpeg(dest):
                reused += 1
                completed += 1
                continue
            group_index = bisect.bisect_right(rg_offsets, local_row) - 1
            in_group = local_row - rg_offsets[group_index]
            by_group[group_index].append((in_group, record))

        for group_idx in sorted(by_group):
            table = pf.read_row_group(group_idx, columns=["image", "label"])
            images = table.column("image")
            group_labels = table.column("label")
            for index, record in by_group[group_idx]:
                observed_label = group_labels[index].as_py()
                if observed_label != record["label"]:
                    raise RuntimeError(f"Label changed for source row {record['source_global_row']}: "
                                       f"expected {record['label']}, found {observed_label}")
                payload = images[index].as_py()
                if not isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected image payload for {record['file']}")
                save_jpeg(payload.get("bytes"), args.output / record["file"])
                completed += 1
                if completed % 500 == 0:
                    print(f"Extracted or reused {completed:,}/{N_TRAIN + N_VAL:,} images", flush=True)

        print(f"Shard {shard_idx + 1:02d}/{len(files)} processed: {path.name}", flush=True)

    if completed != len(plans):
        raise AssertionError(f"Completed {completed}, expected {len(plans)}")

    # Saved-file hashes ensure the manifest describes the actual outputs.
    for record in plans:
        dest = args.output / record["file"]
        if not is_valid_jpeg(dest):
            raise RuntimeError(f"Output missing or corrupt: {dest}")
        record["saved_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()

    manifest = {
        "dataset": DATASET,
        "source_split": "train",
        "validation_type": "disjoint internal holdout from training split; NOT official Places365 validation",
        "seed": args.seed,
        "selection_method": "class-balanced seeded random sampling over all Parquet label rows",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_row_count": int(shard_offsets[-1]),
        "source_parquet_files": [{"file": p.name, "rows": meta["rows"]}
                                 for p, meta in zip(files, metadata)],
        "train_count": N_TRAIN,
        "validation_count": N_VAL,
        "class_count": N_CLASSES,
        "train_per_class": {str(i): int(train_quota[i]) for i in range(N_CLASSES)},
        "validation_per_class": {str(i): int(val_quota[i]) for i in range(N_CLASSES)},
        "images": plans,
    }
    manifest_path = args.output / "selection_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    print(f"SUCCESS: {N_TRAIN} training + {N_VAL} validation images across {N_CLASSES} classes", flush=True)
    print(f"Existing verified images reused: {reused}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
