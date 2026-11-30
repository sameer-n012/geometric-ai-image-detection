"""
Images are 1280x720 dashcam frames.

Input:  data/raw/bdd100k/bdd100k_images_<VARIANT>.zip   (from download_bdd100k.sh)
Output: data/processed/bdd100k/<VARIANT>/               (see data_common.py for the folder format)

Usage:
    uv run python scripts/process_bdd100k.py --variant 100k --splits val --n 500 --seed 123
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path, PurePosixPath

from data_common import DATA_PROCESSED, DATA_RAW, SetWriter, require_new_dir, seeded_sample

SPLITS = ("train", "val", "test")


def split_of(member: str) -> str | None:
    parts = PurePosixPath(member).parts
    return parts[-2] if len(parts) >= 2 and parts[-2] in SPLITS else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("10k", "100k"), default="10k")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "val"])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW / "bdd100k")
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED / "bdd100k")
    args = parser.parse_args()

    zip_path = args.raw_dir / f"bdd100k_images_{args.variant}.zip"
    if not zip_path.exists():
        raise SystemExit(f"Error: {zip_path} not found.")

    out_dir = args.out_dir / args.variant
    require_new_dir(out_dir)
    writer = SetWriter(out_dir, source="bdd100k", subset=args.variant, label="real", generator="", scene="outdoor")

    with zipfile.ZipFile(zip_path) as zf:
        members = [
            i.filename for i in zf.infolist()
            if not i.is_dir() and i.filename.lower().endswith(".jpg") and split_of(i.filename) in args.splits
        ]
        if not members:
            raise SystemExit(f"error: no images for splits {args.splits} in {zip_path}")
        picked = seeded_sample(members, args.n, args.seed)
        print(f"bdd100k {args.variant}: {len(members)} images in splits {args.splits}, taking {len(picked)}")
        for member in picked:
            writer.add(member, PurePosixPath(member).stem, zf.read(member))

    writer.finish({
        "source_archive": str(zip_path),
        "splits": args.splits,
        "images_in_splits": len(members),
        "n": args.n,
        "seed": args.seed,
    })


if __name__ == "__main__":
    main()
