"""
E0: validate geometry test on phone photos.

1. Read data/processed/phone/<scene>/{manifest,exif}.csv (from scripts/process_phone.py).
2. For each photo: preprocess (long side 1024, JPEG q90) -> DeepLSD lines -> RANSAC VPs -> scores with
    the config thresholds. Ground truth = EXIF focal (px) * preprocessing scale.
3. Split photos into a calibration half and an evaluation half. For calibration,
    set the convergence and horizon thresholds so that `target_pass_rate_per_score`
    of the testable photos pass. Camera-validity thresholds are not calibrated.
4. Rescore every photo with the calibrated thresholds; report the pass rate on the evaluation set.

Usage:
    uv run python experiments/e0/run.py [--config experiments/e0/config.json] [--device auto|cpu|mps|cuda]
                                        [--data-dir DIR] [--results-dir DIR] [--limit N] [--run-name NAME]
Output: results/raw/e0/<run>/ (summary.json, per_image.csv, run.json, gallery/*.png)
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    load_config,
    load_rgb,
    make_run_dir,
    read_csv,
    repo_path,
    write_csv,
    write_json,
    write_config,
)

from geometric_detection import FloatArray
from geometric_detection.lines import LineDetector
from geometric_detection.metrics import (
    error_summary,
    proportion,
    quantile_threshold,
    relative_errors,
    split_indices,
)
from geometric_detection.preprocess import PreprocessConfig, prepare
from geometric_detection.scores import ImageScores, Thresholds, score_image
from geometric_detection.visualizer import render_overlay
from geometric_detection.vp import VanishingPoints
from geometric_detection.manhattan import SceneVPs, estimate_scene_vps


class Photo:

    def __init__(self, row: dict[str, str]) -> None:
        self.path = Path(row["path"])
        self.origin = row["origin"]
        self.scene = row["scene"]
        self.sha256 = row["sha256"]
        self.lens_group = row["lens_group"]
        self.model = row["model"]
        self.exif_size = (int(row["width"]), int(row["height"]))
        self.focal_px_exif = float(row["focal_px_exif"]) if row["focal_px_exif"] else None
        self.size: tuple[int, int] = (0, 0)
        self.scale = 1.0
        self.true_focal: float | None = None
        self.segments: FloatArray = np.zeros((0, 4))
        self.vps: VanishingPoints | None = None
        self.scene_vps: SceneVPs | None = None
        self.seconds = 0.0


def load_photos(data_dir: Path, scenes: list[str], lens_groups: list[str]) -> tuple[list[Photo], dict[str, Any]]:
    photos: list[Photo] = []
    counts: dict[str, Any] = {"by_scene": {}, "excluded_by_lens_group": Counter()}

    for scene in scenes:
        scene_dir = data_dir / scene
        manifest_path, exif_path = scene_dir / "manifest.csv", scene_dir / "exif.csv"

        if not manifest_path.exists():
            print(f"{manifest_path} not found; scene '{scene}' skipped", file=sys.stderr)
            continue

        if not exif_path.exists():
            raise SystemExit(f"Error: {exif_path} not found (run scripts/process_phone.py).")

        exif = {r["path"]: r for r in read_csv(exif_path)}
        kept = 0

        for m in read_csv(manifest_path):

            if m["path"] not in exif:
                raise SystemExit(f"Error: {m['path']} is in manifest.csv but not in exif.csv ({scene_dir}).")

            row = {**m, **exif[m["path"]]}
            if row["lens_group"] not in lens_groups:
                counts["excluded_by_lens_group"][row["lens_group"]] += 1
                continue

            photos.append(Photo(row))
            kept += 1

        counts["by_scene"][scene] = kept

    counts["excluded_by_lens_group"] = dict(counts["excluded_by_lens_group"])

    return photos, counts


def analyze(photo: Photo, detector: LineDetector, cfg: dict[str, Any], seed: int) -> None:
    t0 = time.time()
    image = load_rgb(photo.path)
    if (image.shape[1], image.shape[0]) != photo.exif_size:
        raise RuntimeError(f"{photo.path}: size {image.shape[1]}x{image.shape[0]} differs from exif.csv {photo.exif_size}")

    prepared = prepare(image, PreprocessConfig.from_dict(cfg["preprocess"]))

    photo.size = prepared.size
    photo.scale = prepared.scale
    photo.true_focal = None if photo.focal_px_exif is None else photo.focal_px_exif * prepared.scale
    photo.segments = detector.detect(prepared.image, min_length=float(cfg["lines"]["min_length"]))

    rng = np.random.default_rng([seed, int(photo.sha256[:15], 16)])
    scene_vps = estimate_scene_vps(
        photo.segments, photo.size, rng,
        mode=cfg["selection"], thresholds=Thresholds(**cfg["thresholds"]), vp_options=cfg["vp"],
        manhattan_options=cfg["manhattan"], max_match_deg=float(cfg["max_match_deg"]),
    )

    photo.scene_vps = scene_vps
    photo.vps = scene_vps.selected
    photo.seconds = time.time() - t0


def score(photo: Photo, thresholds: Thresholds) -> ImageScores:
    assert photo.vps is not None
    return score_image(photo.segments, photo.vps, photo.size, thresholds)


def horizon_value(s: ImageScores) -> float:
    values = [v for v in (s.horizon.score_deg, s.horizon.collinearity_deg) if v is not None]
    return max(values) if values else float("nan")


def calibrate(scores: list[ImageScores], base: Thresholds, target: float) -> tuple[Thresholds, dict[str, Any]]:

    conv = [s.convergence.score_deg for s in scores if s.convergence.score_deg is not None]
    hor = [horizon_value(s) for s in scores if s.horizon.untestable is None]
    conv_t = quantile_threshold(conv, target)
    hor_t = quantile_threshold(hor, target)
    values = base.to_dict()

    if conv_t is not None:
        values["convergence_deg"] = conv_t
    if hor_t is not None:
        values["horizon_deg"] = hor_t

    info = {
        "convergence_values": len(conv),
        "horizon_values": len(hor),
        "convergence_deg": conv_t,
        "horizon_deg": hor_t
    }

    return Thresholds(**values), info


def pass_summary(scores: list[ImageScores]) -> dict[str, Any]:
    testable = [s.fully_testable for s in scores]
    passed = [s.passed for s in scores]
    any_testable = [
        s.convergence.untestable is None or s.camera.untestable is None or s.horizon.untestable is None for s in scores
    ]

    return {
        "photos": len(scores),
        "fully_testable": proportion(testable).to_dict(),
        "passed_among_fully_testable": proportion(passed, testable).to_dict(),
        "passed_among_any_testable": proportion(passed, any_testable).to_dict(),
        "violated_among_testable": {
            "convergence": proportion([s.convergence.violated for s in scores], [s.convergence.untestable is None for s in scores]).to_dict(),
            "camera_two_vp": proportion([s.camera.two_vp_violated for s in scores], [s.camera.two_vp_untestable is None for s in scores]).to_dict(),
            "camera_three_vp": proportion([s.camera.three_vp_violated for s in scores], [s.camera.three_vp_untestable is None for s in scores]).to_dict(),
            "horizon": proportion([s.horizon.violated for s in scores], [s.horizon.untestable is None for s in scores]).to_dict(),
        },
    }


def untestable_counts(scores: list[ImageScores]) -> dict[str, dict[str, int]]:

    def count(reasons: list[Any]) -> dict[str, int]:
        return dict(Counter(str(r) for r in reasons if r is not None))

    return {
        "convergence": count([s.convergence.untestable for s in scores]),
        "camera_two_vp": count([s.camera.two_vp_untestable for s in scores]),
        "camera_three_vp": count([s.camera.three_vp_untestable for s in scores]),
        "horizon": count([s.horizon.untestable for s in scores]),
    }


def focal_errors(photos: list[Photo], scores: list[ImageScores]) -> tuple[np.ndarray, np.ndarray]:
    truth = np.array([np.nan if p.true_focal is None else p.true_focal for p in photos])
    two = np.array([np.nan if s.camera.two_vp_camera is None else s.camera.two_vp_camera.focal for s in scores])
    three = np.array([np.nan if s.camera.three_vp_camera is None else s.camera.three_vp_camera.focal for s in scores])

    return relative_errors(two, truth), relative_errors(three, truth)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    for key, value in (("device", args.device), ("data_dir", args.data_dir), ("results_dir", args.results_dir)):
        if value is not None:
            cfg[key] = value

    seed = int(cfg["seed"])

    photos, counts = load_photos(repo_path(cfg["data_dir"]), cfg["scenes"], cfg["lens_groups"])
    if args.limit is not None:
        photos = photos[: args.limit]
    if not photos:
        raise SystemExit(
            f"Error: no photos in {repo_path(cfg['data_dir'])} for scenes {cfg['scenes']} and lens groups "
            f"{cfg['lens_groups']}. Put photos in data/raw/phone/{{indoor,outdoor}}/ and run scripts/process_phone.py."
        )

    print(f"{len(photos)} photos {counts['by_scene']}; excluded by lens group: {counts['excluded_by_lens_group']}")

    run_dir = make_run_dir(repo_path(cfg["results_dir"]), args.run_name)
    write_config(run_dir, cfg, {"input_counts": counts, "limit": args.limit})
    detector = LineDetector(repo_path(cfg["weights"]), device=cfg["device"], **cfg["lines"].get("detector", {}))
    print(f"line detector: {detector}")

    for i, photo in enumerate(photos, start=1):
        analyze(photo, detector, cfg, seed)
        if i % 10 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)} analyzed ({photo.seconds:.2f}s last)")

    base = Thresholds(**cfg["thresholds"])
    base_scores = [score(p, base) for p in photos]

    calib_idx, eval_idx = split_indices(len(photos), float(cfg["calibration"]["fraction"]), np.random.default_rng(seed))
    calibrated, calib_info = calibrate(
        [base_scores[i] for i in calib_idx], base, float(cfg["calibration"]["target_pass_rate_per_score"])
    )
    cal_scores = [score(p, calibrated) for p in photos]

    split = np.array(["eval"] * len(photos), dtype=object)
    split[calib_idx] = "calibration"

    err_two, err_three = focal_errors(photos, base_scores)
    err_frame = relative_errors(
        [np.nan if p.scene_vps is None or p.scene_vps.frame is None else p.scene_vps.frame.focal for p in photos],
        [np.nan if p.true_focal is None else p.true_focal for p in photos],
    )
    tol = float(cfg["focal_tolerance"])
    focal = {
        "photos_with_exif_focal": int(sum(p.true_focal is not None for p in photos)),
        "two_vp": error_summary(err_two, (0.05, tol, 0.20)).to_dict(),
        "three_vp": error_summary(err_three, (0.05, tol, 0.20)).to_dict(),
        "manhattan_frame": error_summary(err_frame, (0.05, tol, 0.20)).to_dict(),
    }

    eval_scores = [cal_scores[i] for i in eval_idx]
    eval_summary = pass_summary(eval_scores)
    pass_rate = eval_summary["passed_among_any_testable"]["rate"]

    two_vp_within = focal["two_vp"]["within"][f"{tol:g}"]["rate"]
    two_vp_median = focal["two_vp"]["median"]

    criteria = {
        "focal_median_two_vp_within_tolerance": two_vp_median is not None and two_vp_median <= tol,
        "eval_pass_rate_at_least_target": pass_rate is not None and pass_rate >= float(cfg["target_pass_rate"]),
    }

    summary = {
        "photos": len(photos),
        "input_counts": counts,
        "preprocess": cfg["preprocess"],
        "thresholds_config": base.to_dict(),
        "thresholds_calibrated": calibrated.to_dict(),
        "calibration": {**calib_info, "calibration_photos": len(calib_idx), "eval_photos": len(eval_idx)},
        "focal_vs_exif": focal,
        "eval_half_calibrated": eval_summary,
        "all_photos_calibrated": pass_summary(cal_scores),
        "all_photos_config_thresholds": pass_summary(base_scores),
        "untestable_reasons": untestable_counts(base_scores),
        "by_scene_calibrated": {
            scene: pass_summary([s for s, p in zip(cal_scores, photos) if p.scene == scene])
            for scene in sorted({p.scene for p in photos})
        },
        "criteria": criteria,
        "e0_passed": all(criteria.values()),
        "mean_seconds_per_photo": float(np.mean([p.seconds for p in photos])),
    }

    write_json(run_dir / "summary.json", summary)

    rows: list[dict[str, Any]] = []
    for i, (p, s_base, s_cal) in enumerate(zip(photos, base_scores, cal_scores)):
        rows.append({
            "path": str(p.path),
            "origin": p.origin,
            "scene": p.scene,
            "model": p.model,
            "lens_group": p.lens_group,
            "split": split[i],
            "preprocess_scale": p.scale,
            "true_focal_px": p.true_focal,
            "two_vp_focal_rel_error": err_two[i],
            "three_vp_focal_rel_error": err_three[i],
            "manhattan_focal_rel_error": err_frame[i],
            **(p.scene_vps.to_dict() if p.scene_vps is not None else {}),
            "passed_config_thresholds": s_base.passed,
            "passed_calibrated": s_cal.passed,
            "seconds": p.seconds,
            **s_base.to_dict(),
        })

    write_csv(run_dir / "per_image.csv", rows)

    gallery = run_dir / "gallery"
    gallery.mkdir()
    g_cfg = cfg["gallery"]

    fails = [i for i in eval_idx if not cal_scores[i].passed]
    untestable = [i for i in eval_idx if cal_scores[i].passed and not cal_scores[i].fully_testable]
    passes = [i for i in eval_idx if cal_scores[i].passed and cal_scores[i].fully_testable]
    chosen = (
        [("fail", i) for i in fails[: int(g_cfg["max_failures"])]]
        + [("untestable", i) for i in untestable[: int(g_cfg["max_untestable"])]]
        + [("pass", i) for i in passes[: int(g_cfg["max_passes"])]]
    )

    preprocess_cfg = PreprocessConfig.from_dict(cfg["preprocess"])

    for kind, i in chosen:
        p = photos[i]
        assert p.vps is not None
        image = prepare(load_rgb(p.path), preprocess_cfg).image
        title = f"{kind}: {p.scene}/{p.path.stem}  f_exif={p.true_focal:.0f}px" if p.true_focal else f"{kind}: {p.path.stem}"
        fig = render_overlay(image, p.segments, p.vps, cal_scores[i], title=title)
        fig.savefig(gallery / f"{kind}_{p.scene}_{p.path.stem}.png", dpi=80)

    eval_any_testable = [
        s.convergence.untestable is None or s.camera.untestable is None or s.horizon.untestable is None
        for s in eval_scores
    ]

    print()
    print(f"results: {run_dir}")
    print(f"calibrated thresholds: convergence {calibrated.convergence_deg:.3f} deg, horizon {calibrated.horizon_deg:.3f} deg "
          f"(target {cfg['calibration']['target_pass_rate_per_score']} per score, {len(calib_idx)} calibration photos)")
    print(f"fully testable (all): {proportion([s.fully_testable for s in cal_scores])}")
    print(f"pass rate (eval half, among photos with >= 1 testable score): "
          f"{proportion([s.passed for s in eval_scores], eval_any_testable)}")
    print(f"2-VP focal: median rel err {two_vp_median}, within {tol:.0%}: {two_vp_within}")
    print(f"3-VP focal: median rel err {focal['three_vp']['median']}")
    print(f"untestable reasons: {summary['untestable_reasons']}")
    print(f"E0 criteria: {criteria} -> {'PASSED' if summary['e0_passed'] else 'NOT PASSED'}")


if __name__ == "__main__":
    main()
