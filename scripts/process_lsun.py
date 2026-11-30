"""
Images are JPEG or WebP with shorter side resized to 256px.
Each val LMDB has 300 images. Train LMDBs have 100k to 3M images.

Input:  data/raw/lsun/<CATEGORY>_<SPLIT>_lmdb/   (from download_lsun.sh, already unzipped)
Output: data/processed/lsun/<CATEGORY>_<SPLIT>/  (see data_common.py for the folder format)

Usage:
    uv run python scripts/process_lsun.py kitchen bedroom --split train --n 500 --seed 123
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lmdb

from data_common import DATA_PROCESSED, DATA_RAW, SetWriter, require_new_dir, seeded_sample

INDOOR = ("bedroom", "classroom", "conference_room", "dining_room", "kitchen", "living_room", "restaurant")
OUTDOOR = ("bridge", "church_outdoor", "tower")


def process_category(category: str, split: str, n: int | None, seed: int, raw_dir: Path, out_root: Path) -> None:
    lmdb_dir = raw_dir / f"{category}_{split}_lmdb"
    if not (lmdb_dir / "data.mdb").exists():
        raise SystemExit(f"Error: {lmdb_dir}/data.mdb not found.")

    subset = f"{category}_{split}"
    out_dir = out_root / subset
    require_new_dir(out_dir)
    scene = "outdoor" if category in OUTDOOR else "indoor"
    writer = SetWriter(out_dir, source="lsun", subset=subset, label="real", generator="", scene=scene)

    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False, max_readers=1)
    try:
        with env.begin(write=False) as txn:
            keys = [key.decode("ascii") for key in txn.cursor().iternext(keys=True, values=False)]
            picked = seeded_sample(keys, n, seed)
            print(f"{subset}: {len(keys)} images, taking {len(picked)}")
            for key in picked:
                value = txn.get(key.encode("ascii"))
                if value is None:
                    raise ValueError(f"{subset}: key {key} not in LMDB")
                writer.add(key, key, bytes(value))
    finally:
        env.close()

    writer.finish({"source_lmdb": str(lmdb_dir), "images_in_lmdb": len(keys), "n": n, "seed": seed})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("categories", nargs="*", choices=INDOOR + OUTDOOR)
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW / "lsun")
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED / "lsun")
    args = parser.parse_args()

    categories: list[str] = args.categories or list(INDOOR)
    unknown = [c for c in categories if c not in INDOOR + OUTDOOR]
    if unknown:
        parser.error(f"unknown category(ies): {' '.join(unknown)}")

    for category in categories:
        process_category(category, args.split, args.n, args.seed, args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
