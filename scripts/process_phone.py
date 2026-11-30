"""
Images are JPEG, HEIC, or PNG. All metadata is stripped and the camera EXIF
values are written to `exif.csv` for each scene.

Input:  data/raw/phone/<SCENE>/
Output: data/processed/phone/<SCENE>/  with images, manifest.csv, rejected.csv, config.json, exif.csv.

Usage:
    uv run python scripts/process_phone.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from PIL.ExifTags import IFD, Base
from pillow_heif import register_heif_opener

from data_common import DATA_PROCESSED, DATA_RAW, RejectedRow, SetWriter, require_new_dir
from geometric_detection.camera import focal_px_from_35mm

register_heif_opener()

SCENES = ("indoor", "outdoor")
SUFFIXES = {".jpg", ".jpeg", ".heic", ".heif", ".png"}
JPEG_QUALITY = 95

ULTRAWIDE_MAX_35MM = 20
MAIN_MAX_35MM = 35

EXIF_COLUMNS: tuple[str, ...] = (
    "path",
    "origin",
    "make",
    "model",
    "lens_model",
    "focal_length_mm",
    "focal_35mm",
    "digital_zoom",
    "lens_group",
    "width",
    "height",
    "focal_px_exif",
)


def _num(value: Any) -> float | None:
    """
    EXIF rational / int -> float; None if missing or not positive finite.
    """

    if value is None:
        return None

    try:
        x = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None

    return x if math.isfinite(x) and x > 0 else None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    return str(value).strip().strip("\x00")


def lens_group(focal_35mm: float | None) -> str:
    if focal_35mm is None:
        return "unknown"
    if focal_35mm < ULTRAWIDE_MAX_35MM:
        return "ultrawide"
    if focal_35mm <= MAIN_MAX_35MM:
        return "main"
    return "tele"


def read_camera_exif(im: Image.Image) -> dict[str, Any]:
    exif = im.getexif()
    sub = exif.get_ifd(IFD.Exif)
    focal_35 = _num(sub.get(Base.FocalLengthIn35mmFilm))

    return {
        "make": _text(exif.get(Base.Make)),
        "model": _text(exif.get(Base.Model)),
        "lens_model": _text(sub.get(Base.LensModel)),
        "focal_length_mm": _num(sub.get(Base.FocalLength)),
        "focal_35mm": focal_35,
        "digital_zoom": _num(sub.get(Base.DigitalZoomRatio)),
        "lens_group": lens_group(focal_35),
    }


def strip_and_encode(im: Image.Image) -> tuple[bytes, tuple[int, int]]:
    upright = ImageOps.exif_transpose(im)
    rgb = upright.convert("RGB")
    icc = im.info.get("icc_profile")
    buf = io.BytesIO()

    rgb.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=0, icc_profile=icc)
    data = buf.getvalue()

    with Image.open(io.BytesIO(data)) as check:
        if len(check.getexif()) != 0 or "exif" in check.info:
            raise RuntimeError("EXIF still present after re-encode")

    return data, rgb.size


def find_photos(scene_dir: Path) -> tuple[list[Path], list[Path]]:
    photos: list[Path] = []
    others: list[Path] = []
    for path in sorted(scene_dir.rglob("*")):
        if not path.is_file():
            continue
        (photos if path.suffix.lower() in SUFFIXES else others).append(path)
    return photos, others


def process_scene(scene: str, raw_root: Path, out_root: Path) -> None:
    scene_dir = raw_root / scene
    photos, others = find_photos(scene_dir)
    out_dir = out_root / scene
    require_new_dir(out_dir)
    writer = SetWriter(out_dir, source="phone", subset=scene, label="real", generator="", scene=scene)
    for path in others:
        writer.rejected.append(_rejected(path, raw_root, "unsupported file type"))

    exif_rows: list[dict[str, Any]] = []
    for path in photos:
        origin = path.relative_to(raw_root).as_posix()
        original = path.read_bytes()

        try:
            with Image.open(io.BytesIO(original)) as im:
                camera = read_camera_exif(im)
                data, size = strip_and_encode(im)
        except (OSError, ValueError, SyntaxError) as exc:  # Pillow raises these for unreadable files
            writer.rejected.append(_rejected(path, raw_root, f"cannot read: {type(exc).__name__}: {exc}"))
            continue

        kept_before = len(writer.kept)
        writer.add(origin, hashlib.sha256(original).hexdigest()[:16], data)
        if len(writer.kept) == kept_before:
            continue

        focal_35 = camera["focal_35mm"]
        exif_rows.append({
            "path": writer.kept[-1].path,
            "origin": origin,
            **camera,
            "width": size[0],
            "height": size[1],
            "focal_px_exif": None if focal_35 is None else focal_px_from_35mm(focal_35, size),
        })

    with (out_dir / "exif.csv").open("w", newline="") as fh:
        csv_writer = csv.DictWriter(fh, fieldnames=EXIF_COLUMNS)
        csv_writer.writeheader()
        csv_writer.writerows(exif_rows)

    no_focal = sum(1 for r in exif_rows if r["focal_px_exif"] is None)

    writer.finish({
        "source_dir": str(scene_dir),
        "photos_found": len(photos),
        "other_files": len(others),
        "without_focal_35mm": no_focal,
        "jpeg_quality": JPEG_QUALITY,
    })

    if no_focal:
        print(f"{no_focal} photos have no FocalLengthIn35mmFilm", file=sys.stderr)


def _rejected(path: Path, raw_root: Path, reason: str) -> RejectedRow:
    return RejectedRow(origin=path.relative_to(raw_root).as_posix(), reason=reason)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW / "phone")
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED / "phone")
    args = parser.parse_args()

    raw_root: Path = args.raw_dir
    if not raw_root.is_dir():
        raise SystemExit(f"Error: {raw_root} not found.")

    stray = [p for p in raw_root.iterdir() if p.name not in SCENES]
    if stray:
        raise SystemExit(f"Error: only {SCENES} folders are allowed in {raw_root}; found: {[p.name for p in stray]}")

    scenes = [s for s in SCENES if (raw_root / s).is_dir()]
    if not scenes:
        raise SystemExit(f"Error: no indoor/ or outdoor/ folder in {raw_root}")

    for scene in scenes:
        process_scene(scene, raw_root, args.out_dir)


if __name__ == "__main__":
    main()
