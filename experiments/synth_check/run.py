"""
For each condition, generate scenes from a random known camera (focal length,
principal point, yaw / pitch / roll) with three orthogonal world directions (2 horizontal + vertical):
    - segments point to the true VPs + some noise
    - "inconsistent_deg": vertical VP tilted by this many degrees
    - "pp_offset": principal point moved from the center (unit is half diagonal)
    - "distractor_deg": extra horizontal family, not orthogonal to X / Z
    - "roll_deg": fixed camera roll magnitude instead of `camera.roll_deg_range`
    - "decoy_vertical": extra near-vertical family that is NOT the vertical:
        - {"align": "axis"} -> VP lies on the image y-axis
        - {"deg": D} -> the true vertical VP rotated by +/- D degrees
    - "segments": count
    - "x_width": fraction of width
    - "length_range": min, max length in pixels

Per scene: VP recovery, whether vertical VP is identified, 2-VP / 3-VP focal
error, 3-VP principal point error, and scores.
Per condition: rates with 95 % CIs.

Usage:
    uv run python experiments/synth_check/run.py [--config experiments/synth_check/config.json]
                                                 [--device auto|cpu|mps|cuda] [--run-name NAME]
                                                 [--selection MODE] [--vertical-choice aligned|strongest|length_spread]
Output: results/raw/synth_check/<run>/ (summary.json, per_scene.csv, run.json, gallery/*.png).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, make_run_dir, repo_path, write_csv, write_json, write_config

from geometric_detection import FloatArray, is_finite_point, to_euclidean
from geometric_detection.camera import Camera
from geometric_detection.manhattan import estimate_scene_vps
from geometric_detection.metrics import error_summary, proportion, relative_errors
from geometric_detection.scores import ImageScores, Thresholds, score_image
from geometric_detection.visualizer import render_overlay
from geometric_detection.vp import VERTICAL_CHOICES, VanishingPoints

TRUE_NAMES = ("X", "Z", "vertical")


class Scene:

    def __init__(
        self, camera: Camera, true_vps: FloatArray, segments: FloatArray, true_labels: np.ndarray, image_size: tuple[int, int]
    ) -> None:
        self.camera = camera
        self.true_vps = true_vps
        self.segments = segments
        self.true_labels = true_labels
        self.image_size = image_size


def rotation(yaw: float, pitch: float, roll: float) -> FloatArray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    r_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    r_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    r_roll = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])

    return r_roll @ r_pitch @ r_yaw


def segments_toward(
    vp: FloatArray, n: int, size: tuple[int, int], noise_deg: float, length_range: tuple[float, float], rng: np.random.Generator,
    x_range: tuple[float, float] | None = None,
) -> FloatArray:

    width, height = size
    x_lo, x_hi = x_range if x_range is not None else (10.0, width - 11.0)
    out: list[list[float]] = []

    for _ in range(50 * n):
        if len(out) == n:
            break

        mid = rng.uniform([x_lo, 10], [x_hi, height - 11])
        direction = (to_euclidean(vp) - mid) if is_finite_point(vp) else vp[0:2].copy()

        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            continue

        direction /= norm

        if noise_deg > 0:
            a = math.radians(rng.normal(0, noise_deg))
            direction = np.array(
                [math.cos(a) * direction[0] - math.sin(a) * direction[1], math.sin(a) * direction[0] + math.cos(a) * direction[1]]
            )

        half = rng.uniform(*length_range) / 2
        p1, p2 = mid - half * direction, mid + half * direction
        if min(p1[0], p2[0]) >= 0 and max(p1[0], p2[0]) <= width - 1 and min(p1[1], p2[1]) >= 0 and max(p1[1], p2[1]) <= height - 1:
            out.append([*p1, *p2])

    return np.array(out).reshape(-1, 4)


def random_segments(n: int, size: tuple[int, int], length_range: tuple[float, float], rng: np.random.Generator) -> FloatArray:
    width, height = size
    out: list[list[float]] = []
    while len(out) < n:
        mid = rng.uniform([10, 10], [width - 11, height - 11])
        a = rng.uniform(0, math.pi)
        half = rng.uniform(*length_range) / 2
        d = np.array([math.cos(a), math.sin(a)])
        p1, p2 = mid - half * d, mid + half * d
        if min(p1[0], p2[0]) >= 0 and max(p1[0], p2[0]) <= width - 1 and min(p1[1], p2[1]) >= 0 and max(p1[1], p2[1]) <= height - 1:
            out.append([*p1, *p2])
    return np.array(out).reshape(-1, 4)


def decoy_vertical_vp(vertical: FloatArray, center: FloatArray, decoy: dict[str, Any], rng: np.random.Generator) -> FloatArray:

    finite = is_finite_point(vertical)
    v = to_euclidean(vertical) - center if finite else np.asarray(vertical[0:2], dtype=np.float64)
    norm = float(np.linalg.norm(v))

    if decoy.get("align") == "axis":
        moved = np.array([0.0, math.copysign(norm, float(v[1]))])
    else:
        a = math.radians(float(decoy["deg"])) * float(rng.choice([-1.0, 1.0]))
        moved = np.array([math.cos(a) * v[0] - math.sin(a) * v[1], math.sin(a) * v[0] + math.cos(a) * v[1]])

    out = np.array([*(center + moved), 1.0]) if finite else np.array([*moved, 0.0])

    return out / np.linalg.norm(out)


def make_scene(cfg: dict[str, Any], cond: dict[str, Any], rng: np.random.Generator) -> Scene:
    width, height = cfg["image_size"]
    size = (int(width), int(height))

    cam_cfg = cfg["camera"]
    half_diag = 0.5 * math.hypot(*size)
    focal = rng.uniform(*cam_cfg["focal_ratio_range"]) * max(size)
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    offset = float(cond.get("pp_offset", 0.0)) * half_diag
    angle = rng.uniform(0, 2 * math.pi)

    pp = center + offset * np.array([math.cos(angle), math.sin(angle)])
    camera = Camera(focal, pp)

    ranges = {k: tuple(cam_cfg[k]) for k in ("yaw_deg_range", "pitch_deg_range", "roll_deg_range")}
    if "roll_deg" in cond:
        roll = float(cond["roll_deg"]) * float(rng.choice([-1.0, 1.0]))
        ranges["roll_deg_range"] = (roll, roll)
    r = rotation(*(math.radians(rng.uniform(*ranges[k])) for k in ("yaw_deg_range", "pitch_deg_range", "roll_deg_range")))

    tilt = math.radians(float(cond.get("inconsistent_deg", 0.0)))
    world = [np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([math.sin(tilt), -math.cos(tilt), 0])]
    true_vps = np.array([camera.matrix() @ (r @ d) for d in world])
    true_vps /= np.linalg.norm(true_vps, axis=1, keepdims=True)

    seg_cfg = cfg["segments"]
    length_range = (float(seg_cfg["length_range"][0]), float(seg_cfg["length_range"][1]))
    parts, labels = [], []

    for k, n in enumerate(seg_cfg["per_vp"]):
        s = segments_toward(true_vps[k], int(n), size, float(cond.get("noise_deg", 0.0)), length_range, rng)
        parts.append(s)
        labels.append(np.full(len(s), k))

    if cond.get("distractor_deg"):
        a = math.radians(float(cond["distractor_deg"]))
        d_vp = camera.matrix() @ (r @ np.array([math.cos(a), 0.0, math.sin(a)]))
        d_vp /= np.linalg.norm(d_vp)
        n_d = int(cond.get("distractor_segments", seg_cfg["per_vp"][0]))
        s = segments_toward(d_vp, n_d, size, float(cond.get("noise_deg", 0.0)), length_range, rng)
        parts.append(s)
        labels.append(np.full(len(s), -2))

    decoy = cond.get("decoy_vertical")
    if decoy:
        d_vp = decoy_vertical_vp(true_vps[2], center, decoy, rng)
        x_range = None
        if decoy.get("x_width"):
            strip = float(decoy["x_width"]) * width
            x0 = rng.uniform(0.1 * width, 0.9 * width - strip)
            x_range = (x0, x0 + strip)

        d_len = tuple(float(x) for x in decoy.get("length_range", length_range))
        s = segments_toward(d_vp, int(decoy["segments"]), size, float(cond.get("noise_deg", 0.0)), (d_len[0], d_len[1]), rng, x_range)
        parts.append(s)
        labels.append(np.full(len(s), -3))

    n_in = sum(len(p) for p in parts)
    frac = float(cond.get("outlier_fraction", 0.0))
    n_out = round(frac / (1 - frac) * n_in) if frac > 0 else 0

    if n_out:
        parts.append(random_segments(n_out, size, length_range, rng))
        labels.append(np.full(n_out, -1))

    return Scene(camera, true_vps, np.vstack(parts), np.concatenate(labels), size)


def render(scene: Scene, rng: np.random.Generator) -> np.ndarray:
    width, height = scene.image_size
    img = np.clip(rng.normal(128, 6, (height, width)), 0, 255).astype(np.uint8)

    for x1, y1, x2, y2 in scene.segments:
        color = int(rng.choice([30, 60, 200, 230]))
        p1 = (round(x1 * 16), round(y1 * 16))
        p2 = (round(x2 * 16), round(y2 * 16))
        cv2.line(img, p1, p2, color, thickness=2, lineType=cv2.LINE_AA, shift=4)

    return np.repeat(img[:, :, None], 3, axis=2)


def evaluate(scene: Scene, est: VanishingPoints, scores: ImageScores, match_deg: float) -> dict[str, Any]:

    row: dict[str, Any] = {}
    true_dirs = scene.camera.back_project(scene.true_vps)
    matched: list[int | None] = []

    for k, name in enumerate(TRUE_NAMES):
        if est.count == 0:
            row[f"vp_{name}_error_deg"] = None
            matched.append(None)
            continue

        est_dirs = scene.camera.back_project(est.points)
        errors = np.degrees(np.arccos(np.clip(np.abs(est_dirs @ true_dirs[k]), 0, 1)))
        j = int(np.argmin(errors))
        row[f"vp_{name}_error_deg"] = float(errors[j])
        matched.append(j if errors[j] <= match_deg else None)

    row["all_vps_recovered"] = all(m is not None for m in matched) and len(set(matched)) == 3
    row["vertical_correct"] = matched[2] is not None and est.vertical == matched[2]

    true_f = scene.camera.focal
    two = scores.camera.two_vp_camera
    three = scores.camera.three_vp_camera

    row["true_focal_px"] = true_f
    row["two_vp_focal_rel_error"] = None if two is None else abs(two.focal - true_f) / true_f
    row["three_vp_focal_rel_error"] = None if three is None else abs(three.focal - true_f) / true_f

    pp = scores.camera.three_vp_principal_point
    half_diag = 0.5 * math.hypot(*scene.image_size)
    row["three_vp_pp_error"] = None if pp is None else float(np.linalg.norm(pp - scene.camera.principal_point) / half_diag)

    return row


def summarize(rows: list[dict[str, Any]], inconsistent: bool) -> dict[str, Any]:

    def col(name: str) -> np.ndarray:
        return np.array([np.nan if r[name] is None else float(r[name]) for r in rows])

    passed = np.array([bool(r["passed"]) for r in rows])
    testable = np.array([bool(r["fully_testable"]) for r in rows])
    true_f = col("true_focal_px")

    summary: dict[str, Any] = {
        "scenes": len(rows),
        "all_vps_recovered": proportion([r["all_vps_recovered"] for r in rows]).to_dict(),
        "vertical_correct": proportion([r["vertical_correct"] for r in rows]).to_dict(),
        "fully_testable": proportion(testable).to_dict(),
        "vp_error_deg_median": {
            n: (float(np.nanmedian(col(f"vp_{n}_error_deg"))) if np.isfinite(col(f"vp_{n}_error_deg")).any() else None)
            for n in TRUE_NAMES
        },
        "two_vp_focal": error_summary(col("two_vp_focal_rel_error")).to_dict(),
        "three_vp_focal": error_summary(relative_errors(col("three_vp_focal_px"), true_f)).to_dict(),
        "manhattan_focal": error_summary(col("manhattan_focal_rel_error")).to_dict(),
        "three_vp_pp_error_median": float(np.nanmedian(col("three_vp_pp_error"))) if np.isfinite(col("three_vp_pp_error")).any() else None,
    }

    key = "detected (failed, among testable)" if inconsistent else "passed (among testable)"
    summary[key] = proportion(~passed if inconsistent else passed, testable).to_dict()

    for score in ("convergence", "two_vp", "three_vp", "horizon"):
        summary[f"{score}_violated (among testable)"] = proportion(
            [bool(r[f"{score}_violated"]) for r in rows], [r[f"{score}_untestable"] == "" for r in rows]
        ).to_dict()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--selection", choices=("strongest", "valid_pair", "frame"), default=None)

    parser.add_argument("--vertical-choice", choices=VERTICAL_CHOICES, default=None)

    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.selection is not None:
        cfg["selection"] = args.selection
    if args.vertical_choice is not None:
        cfg["vp"]["vertical_choice"] = args.vertical_choice

    run_dir = make_run_dir(repo_path(cfg["results_dir"]), args.run_name)
    write_config(run_dir, cfg)

    gallery = run_dir / "gallery"
    gallery.mkdir()

    thresholds = Thresholds(**cfg.get("thresholds", {}))
    vp_cfg = cfg["vp"]
    seed = int(cfg["seed"])

    detector = None

    if any(c.get("render") for c in cfg["conditions"]):
        from geometric_detection.lines import LineDetector

        detector = LineDetector(repo_path(cfg["weights"]), device=cfg.get("device", "auto"))
        print(f"line detector: {detector}")

    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for ci, cond in enumerate(cfg["conditions"]):
        name = cond["name"]
        n_scenes = int(cond.get("scenes", cfg["scenes_per_condition"]))
        inconsistent = float(cond.get("inconsistent_deg", 0.0)) > 0
        rows: list[dict[str, Any]] = []
        gallery_left = int(cfg.get("gallery_per_condition", 3))

        t0 = time.time()
        for si in range(n_scenes):
            scene_rng = np.random.default_rng([seed, ci, si, 0])
            scene = make_scene(cfg, cond, scene_rng)
            image = None

            if cond.get("render"):
                assert detector is not None
                image = render(scene, scene_rng)
                segments = detector.detect(image, min_length=float(cfg["lines"]["min_length"]))

            else:
                segments = scene.segments

            scene_vps = estimate_scene_vps(
                segments, scene.image_size, np.random.default_rng([seed, ci, si, 1]),
                mode=cfg["selection"], thresholds=thresholds, vp_options=vp_cfg,
                manhattan_options=cfg["manhattan"], max_match_deg=float(cfg["max_match_deg"]),
            )

            est, frame = scene_vps.selected, scene_vps.frame
            scores = score_image(segments, est, scene.image_size, thresholds)

            row = {"condition": name, "scene": si, **evaluate(scene, est, scores, float(cfg["vp_match_deg"])), **scores.to_dict()}
            row["manhattan_focal_rel_error"] = (
                None if frame is None else abs(frame.focal - scene.camera.focal) / scene.camera.focal
            )
            rows.append(row)

            unexpected = (scores.passed and inconsistent) or (not inconsistent and (not scores.passed or not row["all_vps_recovered"]))

            if unexpected and gallery_left > 0:
                gallery_left -= 1
                canvas = image if image is not None else np.full((scene.image_size[1], scene.image_size[0], 3), 128, np.uint8)
                fig = render_overlay(canvas, segments, est, scores, title=f"{name} scene {si}")
                fig.savefig(gallery / f"{name}_{si:03d}.png", dpi=70)

        summaries[name] = {"condition": cond, **summarize(rows, inconsistent)}
        all_rows.extend(rows)
        s = summaries[name]
        verdict_key = "detected (failed, among testable)" if inconsistent else "passed (among testable)"

        print(
            f"{name:22s} n={n_scenes:3d}  VPs recovered {100 * (s['all_vps_recovered']['rate'] or 0):5.1f}%\n"
            f"vertical ok {100 * (s['vertical_correct']['rate'] or 0):5.1f}%\n"
            f"{verdict_key.split(' ')[0]} {100 * (s[verdict_key]['rate'] or 0):5.1f}%\n"
            f"3-VP f err med {s['three_vp_focal']['median'] if s['three_vp_focal']['median'] is not None else float('nan'):.4f}\n"
            f"({time.time() - t0:.1f}s)"
        )

    write_csv(run_dir / "per_scene.csv", all_rows)
    write_json(run_dir / "summary.json", {"thresholds": thresholds.to_dict(), "conditions": summaries})
    print(f"results: {run_dir}")


if __name__ == "__main__":
    main()
