"""
Shared helpers for experiment scripts: config, run folders, provenance, CSV / JSON output, image loading.

File I/O lives here, not in the `geometric_detection` package.
Import from an experiment's run.py with:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import ...
"""

from __future__ import annotations

import csv
import datetime
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        config = json.load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"{path}: the config must be a JSON object")

    return config


def make_run_dir(base: Path, name: str | None = None) -> Path:
    run_name = name or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = base / run_name
    if run_dir.exists():
        raise SystemExit(f"Error: run folder {run_dir} already exists.")

    run_dir.mkdir(parents=True)
    return run_dir


def write_config(run_dir: Path, config: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    record = {
        "config": config,
        "started_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    write_json(run_dir / "run.json", record)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(_jsonable(data), indent=2) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _jsonable(v) for k, v in row.items()})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def load_rgb(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
