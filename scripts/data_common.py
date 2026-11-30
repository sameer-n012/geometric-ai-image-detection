"""
Shared helpers for the data processing scripts.
Resizing and re-encoding are not done here; they will be done in geometry.preprocess.

Each processing script writes one output folder per image set:
    <out_dir>/
        <images>            image bytes
        manifest.csv        one row per successful image
        rejected.csv        one row per failed image
        config.json         script config arguments
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"

EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp"
}


@dataclass(frozen=True)
class ManifestRow:
    path:       str     # image path
    source:     str     # "sarkar1024", "bdd100k", "lsun"
    subset:     str     # set or category name, for example "SDXL_Indoor_1024" or "kitchen_val"
    label:      str     # "real" or "fake"
    generator:  str     # generator name for fakes, "" for real images
    scene:      str     # "indoor" or "outdoor"
    width:      int     # image width in pixels
    height:     int     # image height in pixels
    format:     str     # pillow format name, for example "JPEG"
    sha256:     str     # hash of the stored bytes
    origin:     str     # member name in the archive, or LMDB key


@dataclass(frozen=True)
class RejectedRow:
    origin: str
    reason: str


@dataclass(frozen=True)
class DecodedInfo:
    width: int
    height: int
    format: str
    extension: str


def decode_info(data: bytes) -> DecodedInfo:
    """
    Decode image and return size and format.
    """

    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            width, height = im.size
            _ = im.load()
    except Exception as exc:
        raise ValueError(f"decode failed: {type(exc).__name__}: {exc}") from exc
    if fmt is None or fmt not in EXTENSIONS:
        raise ValueError(f"unexpected image format: {fmt}")
    return DecodedInfo(width=width, height=height, format=fmt, extension=EXTENSIONS[fmt])


def seeded_sample(items: list[str], n: int | None, seed: int) -> list[str]:
    """
    Return sorted n-sample.
    """

    ordered = sorted(items)
    if n is None or n >= len(ordered):
        return ordered
    if n <= 0:
        return []
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(ordered), size=n, replace=False)
    return sorted(ordered[i] for i in picked)


def require_new_dir(out_dir: Path) -> None:
    """
    Create output directory. Exit if it already exists and is not empty.
    """
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"Error: {out_dir} is not empty.")
    out_dir.mkdir(parents=True, exist_ok=True)


class SetWriter:
    """
    Writes images and the three metadata files of one output folder.
    """

    def __init__(self, out_dir: Path, *, source: str, subset: str, label: str, generator: str, scene: str) -> None:
        self.out_dir = out_dir
        self._fixed = {
            "source": source,
            "subset": subset,
            "label": label,
            "generator": generator,
            "scene": scene
        }
        self.kept: list[ManifestRow] = []
        self.rejected: list[RejectedRow] = []
        self._used_names: set[str] = set()

    def add(self, origin: str, stem: str, data: bytes) -> None:
        """
        Check and store one image.
        """

        try:
            info = decode_info(data)
        except ValueError as exc:
            self.rejected.append(RejectedRow(origin=origin, reason=str(exc)))
            return

        name = stem + info.extension
        if name in self._used_names:
            self.rejected.append(RejectedRow(origin=origin, reason=f"duplicate name {name}"))
            return

        self._used_names.add(name)
        dest = (self.out_dir / name).resolve()
        dest.write_bytes(data)
        self.kept.append(
            ManifestRow(
                path=dest.as_posix(),
                width=info.width,
                height=info.height,
                format=info.format,
                sha256=hashlib.sha256(data).hexdigest(),
                origin=origin,
                **self._fixed,
            )
        )

    def finish(self, config: dict[str, Any]) -> None:
        """
        Write metadata files.
        """

        _write_csv(self.out_dir / "manifest.csv", ManifestRow, sorted(self.kept, key=lambda r: r.path))
        _write_csv(self.out_dir / "rejected.csv", RejectedRow, self.rejected)
        record = {
            **config,
            **self._fixed,
            "kept": len(self.kept),
            "rejected": len(self.rejected),
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        }
        (self.out_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"  {self._fixed['subset']}: kept {len(self.kept)}, rejected {len(self.rejected)} -> {self.out_dir}")


def _write_csv(path: Path, row_type: type[Any], rows: list[Any]) -> None:
    """
    Writes a CSV file.
    """
    names = [f.name for f in fields(row_type)]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
