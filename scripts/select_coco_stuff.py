#!/usr/bin/env python3
"""Select class-coverage-oriented COCO-Stuff train/val image IDs.

Reads the COCO-Stuff *annotation ZIP only*, not the image ZIPs.
Outputs a manifest of selected image IDs and observed class coverage.
Use as a CPU Slurm job, not on an HPC login node.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image


MASK_NAME = re.compile(r"^(train2017|val2017)/(\d{12})\.png$")


def inspect_masks(zf, split):
    infos = [(info.filename, info.file_size) for info in zf.infolist()
             if MASK_NAME.fullmatch(info.filename) and info.filename.startswith(split + "/")]
    if not infos:
        raise RuntimeError(f"No {split}/<12-digit-id>.png mask files found in ZIP")
    infos.sort()
    result = {}
    print(f"Reading {len(infos)} segmentation masks in {split}...", flush=True)
    for i, (name, _) in enumerate(infos, 1):
        with zf.open(name) as member:
            with Image.open(member) as img:
                # PNG is indexed: preserve its exact label indices; never convert to RGB.
                pixels = np.asarray(img)
                labels = set(int(x) for x in np.unique(pixels) if int(x) != 255)
        if any(x < 0 or x > 181 for x in labels):
            raise ValueError(f"Unexpected pixel value in {name}: {sorted(labels)}")
        image_id = name.rsplit('/', 1)[-1][:-4]
        result[image_id] = tuple(sorted(labels))
        if i % 10000 == 0 or i == len(infos):
            print(f"  {split}: {i}/{len(infos)} masks scanned", flush=True)
    return result


def select_balanced(records, count, seed):
    """Aim for >= ceil(count / observed_class_count) appearances per class.

    An image can count for several labels. Rare classes are addressed first.
    This is a coverage heuristic, not a guarantee of equal class frequencies.
    """
    if len(records) < count:
        raise RuntimeError(f"Only {len(records)} annotated images; need {count}")
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for image_id, labels in records.items():
        for label in labels:
            buckets[label].append(image_id)
    if not buckets:
        raise RuntimeError("No labelled classes in annotation images")
    for candidates in buckets.values():
        candidates.sort()
        rng.shuffle(candidates)
    classes = sorted(buckets, key=lambda label: (len(buckets[label]), label))
    target = math.ceil(count / len(classes))
    coverage = Counter()
    chosen = []
    chosen_ids = set()

    def add(image_id):
        chosen.append(image_id)
        chosen_ids.add(image_id)
        coverage.update(records[image_id])

    # Rare labels have first choice. Multi-label images credit all their labels.
    # Iteration in passes improves balance across remaining classes.
    while len(chosen) < count:
        progressed = False
        for label in classes:
            if coverage[label] >= min(target, len(buckets[label])):
                continue
            if len(chosen) >= count:
                break
            # A deterministic random list combined with limited lookahead
            # favors images that help other under-covered classes.
            possible = []
            for image_id in buckets[label]:
                if image_id not in chosen_ids:
                    possible.append(image_id)
                    if len(possible) == 32:
                        break
            if not possible:
                continue
            image_id = max(
                possible,
                key=lambda ident: (
                    sum(1 for cl in records[ident]
                        if coverage[cl] < min(target, len(buckets[cl]))),
                    -len(records[ident]),
                ),
            )
            add(image_id)
            progressed = True
        if not progressed:
            break

    # Fill remaining slots with a deterministic random selection.
    if len(chosen) < count:
        remaining = sorted(set(records) - chosen_ids)
        rng.shuffle(remaining)
        for image_id in remaining[: count - len(chosen)]:
            add(image_id)
    assert len(chosen) == count
    observed = sorted(buckets)
    report = {
        "available_annotated_images": len(records),
        "observed_class_count": len(observed),
        "observed_pixel_label_ids": observed,
        "per_class_target_heuristic": target,
        "selected_class_counts": {str(k): coverage[k] for k in observed},
        "available_class_counts": {str(k): len(buckets[k]) for k in observed},
        "classes_below_target": [int(k) for k in observed if coverage[k] < target],
        "min_observed_coverage": min(coverage[k] for k in observed),
        "max_observed_coverage": max(coverage[k] for k in observed),
    }
    # Order selection by image ID for transparent archive extraction.
    chosen.sort()
    return chosen, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--annotations-zip', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--train-count', type=int, default=8000)
    ap.add_argument('--val-count', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.train_count < 1 or args.val_count < 1:
        ap.error('counts must be positive')
    if not args.annotations_zip.is_file():
        ap.error(f'annotation ZIP not found: {args.annotations_zip}')

    with ZipFile(args.annotations_zip) as zf:
        train = inspect_masks(zf, 'train2017')
        val = inspect_masks(zf, 'val2017')

    train_ids, train_report = select_balanced(train, args.train_count, args.seed)
    val_ids, val_report = select_balanced(val, args.val_count, args.seed + 1)
    overlap = sorted(set(train_ids) & set(val_ids))
    if overlap:
        raise RuntimeError(f"Unexpected train/validation image ID overlap: {overlap[:3]}")

    output = {
        'dataset': 'COCO-Stuff on COCO 2017',
        'annotation_archive': args.annotations_zip.name,
        'seed': args.seed,
        'selection_method': 'annotation-index coverage heuristic with rare-label priority',
        'mask_pixel_values': '0-181 = indexed labels, 255 = void; exclude void',
        'selection_time_utc': datetime.now(timezone.utc).isoformat(),
        'train': {'count': len(train_ids), 'image_ids': train_ids, 'coverage': train_report},
        'validation': {'count': len(val_ids), 'image_ids': val_ids, 'coverage': val_report},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    temp.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    temp.replace(args.output)
    print(f"Selected train={len(train_ids)}, validation={len(val_ids)}", flush=True)
    print(f"Train classes observed: {train_report['observed_class_count']}; "
          f"below target: {len(train_report['classes_below_target'])}", flush=True)
    print(f"Val classes observed: {val_report['observed_class_count']}; "
          f"below target: {len(val_report['classes_below_target'])}", flush=True)
    print(f"Saved: {args.output}", flush=True)


if __name__ == '__main__':
    main()
