#!/usr/bin/env python3
"""Extract selected COCO 2017 JPEGs from verified archives using a manifest.

Runs on an allocated CPU node, not on a shared login node. Uses only the
Python standard library and never unpacks unselected archive contents.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile


def selected_ids(manifest: dict, split: str, expected: int) -> list[str]:
    section = manifest.get(split)
    if not isinstance(section, dict):
        raise ValueError(f"Manifest does not contain a '{split}' section")
    ids = section.get('image_ids')
    if not isinstance(ids, list) or len(ids) != expected:
        raise ValueError(f"{split}: expected {expected} image IDs, found {len(ids) if isinstance(ids, list) else 'invalid'}")
    if section.get('count') != expected:
        raise ValueError(f"{split}: reported count does not match {expected}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split}: duplicate IDs")
    if any(not isinstance(v, str) or len(v) != 12 or not v.isascii() or not v.isdigit() for v in ids):
        raise ValueError(f"{split}: IDs must be 12-digit decimal strings")
    return ids


def extract_split(root: Path, split: str, ids: list[str], archive_name: str) -> None:
    archive = root / 'downloads' / archive_name
    if not archive.is_file():
        raise FileNotFoundError(f"Missing archive: {archive}")

    dest = root / 'data' / split
    dest.mkdir(parents=True, exist_ok=True)
    requested = set(ids)
    print(f"{split}: indexing archive {archive_name} for {len(requested)} selected images", flush=True)

    start = time.monotonic()
    with zipfile.ZipFile(archive, 'r') as zf:
        matches: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            if p.suffix.lower() != '.jpg' or p.stem not in requested:
                continue
            image_id = p.stem
            if image_id in matches:
                raise RuntimeError(f"Ambiguous ZIP entries for {split} image {image_id}")
            matches[image_id] = info
        missing = requested - matches.keys()
        if missing:
            raise RuntimeError(f"{split}: {len(missing)} selected JPEGs absent from {archive_name}. Examples: {sorted(missing)[:5]}")
        print(f"{split}: verified all {len(matches)} selected JPEGs exist in archive", flush=True)

        extracted = 0
        skipped = 0
        for i, image_id in enumerate(ids, 1):
            out = dest / f'{image_id}.jpg'
            if out.exists() and out.stat().st_size > 0:
                skipped += 1
            else:
                temp = dest / f'.{image_id}.jpg.part'
                try:
                    with zf.open(matches[image_id], 'r') as src, temp.open('wb') as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                    if temp.stat().st_size == 0:
                        raise RuntimeError(f"Empty extraction: {image_id}")
                    temp.replace(out)  # Atomically publish complete file
                    extracted += 1
                finally:
                    temp.unlink(missing_ok=True)
            if i % 1000 == 0 or i == len(ids):
                print(f"{split}: {i}/{len(ids)} checked, {extracted} extracted, {skipped} already present", flush=True)

    found = {p.stem for p in dest.glob('*.jpg') if p.is_file() and p.stat().st_size > 0}
    if not requested.issubset(found):
        raise RuntimeError(f"{split}: {len(requested-found)} selected images missing after extraction")
    print(f"{split}: success; {len(requested)} selected images exist, elapsed {time.monotonic()-start:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Absolute final-coco workspace directory')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / 'data' / 'selection_manifest.json').read_text())
    train_ids = selected_ids(manifest, 'train', 8000)
    val_ids = selected_ids(manifest, 'validation', 1000)
    if set(train_ids) & set(val_ids):
        raise ValueError('Train and validation image IDs overlap')
    print(f"Workspace: {root}", flush=True)
    extract_split(root, 'train', train_ids, 'train2017.zip')
    extract_split(root, 'validation', val_ids, 'val2017.zip')
    print('SELECTIVE COCO EXTRACTION COMPLETED SUCCESSFULLY', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr, flush=True)
        raise
