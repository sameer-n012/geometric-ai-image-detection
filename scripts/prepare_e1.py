"""Extract matched real, SDXL, and PixArt images from the Sarkar release."""

import argparse
import csv
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENES = ("indoor", "outdoor")
FIELDS = (
    "path", "release", "scene", "split", "label", "model", "source_id",
    "pair_id", "source_archive", "source_member", "caption",
)


def archive_members(archive, split):
    root = Path(archive.filename).stem
    pattern = re.compile(rf"{re.escape(root)}/{split}/(real|gen)/([0-9]+)\.jpg")
    members = {"real": {}, "gen": {}}
    for member in archive.namelist():
        match = pattern.fullmatch(member)
        if match:
            label, source_id = match.groups()
            if source_id in members[label]:
                raise ValueError(f"duplicate member {member} in {root}.zip")
            members[label][source_id] = member
    return members


def real_image_index(archive, members):
    """Index unambiguous real images with a corresponding generated image."""
    index = {}
    for source_id in members["real"].keys() & members["gen"].keys():
        info = archive.getinfo(members["real"][source_id])
        signature = (info.file_size, info.CRC)
        index[signature] = None if signature in index else source_id
    return {signature: source_id for signature, source_id in index.items() if source_id is not None}


def extract_scene(archives_dir, destination, manifest, release, scene, split, count, rng):
    if release == "recent":
        sdxl_name = f"Recent_SDXL_{scene.title()}.zip"
        pixart_name = f"Recent_Pixart_{scene.title()}.zip"
    else:
        sdxl_name = f"SDXL_{scene.title()}.zip"
        pixart_name = f"PixArt_{scene.title()}.zip"

    with ZipFile(archives_dir / sdxl_name) as sdxl, ZipFile(archives_dir / pixart_name) as pixart:
        sdxl_members = archive_members(sdxl, split)
        pixart_members = archive_members(pixart, split)
        sdxl_index = real_image_index(sdxl, sdxl_members)
        pixart_index = real_image_index(pixart, pixart_members)
        candidates = sorted(
            (sdxl_index[key], pixart_index[key])
            for key in sdxl_index.keys() & pixart_index.keys()
        )
        if count > len(candidates):
            raise ValueError(
                f"{scene} {split}: requested {count} triplets, found {len(candidates)} matching real images"
            )

        for folder in ("real", "sdxl", "pixart"):
            (destination / scene / folder).mkdir(parents=True)

        for sdxl_id, pixart_id in rng.sample(candidates, count):
            sdxl_real = sdxl_members["real"][sdxl_id]
            pixart_real = pixart_members["real"][pixart_id]
            real_bytes = sdxl.read(sdxl_real)
            if real_bytes != pixart.read(pixart_real):
                raise ValueError(f"{scene} {split}: real images for SDXL {sdxl_id} and PixArt {pixart_id} differ")

            pair_id = f"sarkar/{release}/{scene}/{split}/{sdxl_id}"
            sdxl_gen = sdxl_members["gen"][sdxl_id]
            pixart_gen = pixart_members["gen"][pixart_id]
            images = (
                ("real", "", sdxl_id, sdxl_name, sdxl_real, real_bytes),
                ("generated", "sdxl", sdxl_id, sdxl_name, sdxl_gen, sdxl.read(sdxl_gen)),
                ("generated", "pixart", pixart_id, pixart_name, pixart_gen, pixart.read(pixart_gen)),
            )
            for label, model, source_id, archive_name, member, image_bytes in images:
                relative_path = Path(scene) / (model or "real") / f"{source_id}.jpg"
                (destination / relative_path).write_bytes(image_bytes)
                manifest.writerow({
                    "path": relative_path.as_posix(), "release": release, "scene": scene,
                    "split": split, "label": label, "model": model, "source_id": source_id,
                    "pair_id": pair_id, "source_archive": archive_name, "source_member": member,
                    "caption": "",
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recent", action="store_true", help="use the small recent-image test release")
    parser.add_argument("--split", choices=("test", "val", "train"), default="test")
    parser.add_argument("--count", type=int, help="triplets per scene (default: 1000, or 10 with --recent)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--archives-dir", type=Path, default=REPO_ROOT / "data/raw/sarkar")
    parser.add_argument("--output", type=Path, help="new directory for images and manifest.csv")
    args = parser.parse_args()

    if args.recent and args.split != "test":
        parser.error("the recent-image release only contains the test split")
    count = args.count if args.count is not None else (10 if args.recent else 1000)
    if count < 1:
        parser.error("--count must be positive")
    release = "recent" if args.recent else "standard"
    output = args.output or REPO_ROOT / "data" / ("e1_recent" if args.recent else "e1")
    if output.exists():
        parser.error(f"output already exists: {output}")

    rng = random.Random(args.seed)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as work_dir:
            destination = Path(work_dir) / "dataset"
            destination.mkdir()
            with (destination / "manifest.csv").open("w", newline="", encoding="utf-8") as csv_file:
                manifest = csv.DictWriter(csv_file, fieldnames=FIELDS)
                manifest.writeheader()
                for scene in SCENES:
                    extract_scene(
                        args.archives_dir, destination, manifest, release, scene, args.split, count, rng
                    )
            destination.rename(output)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Wrote {count} triplets per scene ({count * len(SCENES) * 3} images) to {output}")


if __name__ == "__main__":
    main()
