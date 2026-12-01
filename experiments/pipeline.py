"""
Per-image pipeline:
    load -> preprocess -> LineDetector -> manhattan.estimate_scene_vps -> scores.score_image
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import load_rgb, read_csv, repo_path

from geometric_detection import FloatArray
from geometric_detection.lines import LineDetector
from geometric_detection.manhattan import SceneVPs, estimate_scene_vps
from geometric_detection.preprocess import PreprocessConfig, prepare
from geometric_detection.scores import ImageScores, Thresholds, score_image

CACHE_ROOT = "data/cache/lines"


class Item:

    def __init__(self, source: str, row: dict[str, str]) -> None:
        self.source = source
        self.path = Path(row["path"])
        self.sha256 = row["sha256"]
        self.label = row["label"]
        self.generator = row["generator"]
        self.scene = row["scene"]
        self.size: tuple[int, int] = (0, 0)
        self.segments: FloatArray = np.zeros((0, 4))
        self.scene_vps: SceneVPs | None = None
        self.seconds = 0.0
        self.cached = False


def load_items(source: str, set_dir: Path, limit: int | None = None) -> list[Item]:
    manifest = set_dir / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Error: {manifest} not found (run the matching scripts/process_*.py first).")

    rows = read_csv(manifest)
    if not rows:
        raise SystemExit(f"Error: {manifest} has no images.")

    items = [Item(source, r) for r in rows]

    return items[:limit] if limit is not None else items


def cache_key(cfg: dict[str, Any]) -> str:
    payload = {"preprocess": cfg["preprocess"], "lines": cfg["lines"], "weights": Path(cfg["weights"]).name}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


class Pipeline:

    def __init__(self, cfg: dict[str, Any], *, use_cache: bool = True) -> None:
        self.cfg = cfg
        self.seed = int(cfg["seed"])
        self.preprocess = PreprocessConfig.from_dict(cfg["preprocess"])
        self.thresholds = Thresholds(**cfg["thresholds"])
        self.use_cache = use_cache
        self.cache_dir = repo_path(CACHE_ROOT) / cache_key(cfg)
        self._detector: LineDetector | None = None

    def detector(self) -> LineDetector:
        if self._detector is None:
            self._detector = LineDetector(
                repo_path(self.cfg["weights"]), device=self.cfg["device"], **self.cfg["lines"].get("detector", {})
            )
            print(f"Line detector: {self._detector}")

        return self._detector

    def _lines(self, item: Item) -> tuple[FloatArray, tuple[int, int], bool]:
        path = self.cache_dir / f"{item.sha256}.npz"
        if self.use_cache and path.exists():
            with np.load(path) as data:
                return np.asarray(data["segments"], dtype=np.float64), (int(data["size"][0]), int(data["size"][1])), True

        prepared = prepare(load_rgb(item.path), self.preprocess)
        segments = self.detector().detect(prepared.image, min_length=float(self.cfg["lines"]["min_length"]))

        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(path, segments=segments, size=np.array(prepared.size))

        return segments, prepared.size, False

    def analyze(self, item: Item) -> None:
        t0 = time.time()
        item.segments, item.size, item.cached = self._lines(item)
        rng = np.random.default_rng([self.seed, int(item.sha256[:15], 16)])

        item.scene_vps = estimate_scene_vps(
            item.segments, item.size, rng,
            mode=self.cfg["selection"], thresholds=self.thresholds, vp_options=self.cfg["vp"],
            manhattan_options=self.cfg["manhattan"], max_match_deg=float(self.cfg["max_match_deg"]),
        )

        item.seconds = time.time() - t0

    def score(self, item: Item) -> ImageScores:
        if item.scene_vps is None:
            raise RuntimeError(f"{item.path}: analyze() was not called")

        return score_image(item.segments, item.scene_vps.selected, item.size, self.thresholds)
