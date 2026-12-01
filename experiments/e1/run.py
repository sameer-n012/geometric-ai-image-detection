"""
E1: replicate Sarkar et al.

Continuous score per test (normalized):
    - convergence:  convergence_deg / thresholds.convergence_deg
    - camera_2vp:   +inf if f^2 <= 0, else max(ratio / focal_ratio_max, focal_ratio_min / ratio),
                        ratio = f / max(W, H)
    - camera_3vp:   +inf if f^2 <= 0, else max(|dx| / (W / 2), |dy| / (H / 2)) of
                        the 3-VP principal point
    - horizon:      max(elevation score, farid collinearity) / thresholds.horizon_deg
    - combined:     max of the testable normalized scores; 0 if no score is testable
                        (the image cannot be flagged, so it counts as "real"). Training-free: no fitted weights.

Per-score AUC uses only images where that score is testable.
The combined AUC uses all images.

Usage:
    uv run python experiments/e1/run.py [--config experiments/e1/config.json] [--device auto|cpu|mps|cuda]
                                        [--limit N] [--sources NAME ...] [--run-name NAME] [--no-cache]
Output: results/raw/e1/<run>/ (run.json, per_image.csv, summary.json, roc_<comparison>.png, gallery/*.png).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, load_rgb, make_run_dir, repo_path, write_config, write_csv, write_json
from pipeline import Item, Pipeline, load_items

from geometric_detection import image_center
from geometric_detection.metrics import detection_summary, proportion
from geometric_detection.preprocess import prepare
from geometric_detection.scores import ImageScores, Thresholds
from geometric_detection.visualizer import render_overlay

SCORES = ("convergence", "camera_2vp", "camera_3vp", "horizon")
COLORS = {"convergence": "#257de0", "camera_2vp": "#f47230", "camera_3vp": "#00b894", "horizon": "#f2a600", "combined": "#333333"}


def normalized_scores(s: ImageScores, size: tuple[int, int], t: Thresholds) -> dict[str, float | None]:
    out: dict[str, float | None] = dict.fromkeys(SCORES)
    c, k, h = s.convergence, s.camera, s.horizon

    if c.untestable is None and c.score_deg is not None:
        out["convergence"] = c.score_deg / t.convergence_deg

    if k.two_vp_untestable is None and k.two_vp_focal_squared is not None:
        if k.two_vp_focal_squared <= 0 or not k.two_vp_focal_ratio:
            out["camera_2vp"] = math.inf
        else:
            r = k.two_vp_focal_ratio
            out["camera_2vp"] = max(r / t.focal_ratio_max, t.focal_ratio_min / r)

    if k.three_vp_untestable is None and k.three_vp_focal_squared is not None:
        if k.three_vp_focal_squared <= 0 or k.three_vp_principal_point is None:
            out["camera_3vp"] = math.inf
        else:
            d = np.abs(np.asarray(k.three_vp_principal_point) - image_center(size))
            out["camera_3vp"] = float(max(d[0] / (size[0] / 2), d[1] / (size[1] / 2)))

    values = [v for v in (h.score_deg, h.collinearity_deg) if v is not None]
    if h.untestable is None and values:
        out["horizon"] = max(values) / t.horizon_deg

    return out


def combined(norm: dict[str, float | None]) -> float:
    values = [v for v in norm.values() if v is not None]
    return max(values) if values else 0.0


def any_testable(s: ImageScores) -> bool:
    return s.convergence.untestable is None or s.camera.untestable is None or s.horizon.untestable is None


def source_summary(scores: list[ImageScores], norms: list[dict[str, float | None]]) -> dict[str, Any]:
    flags = {
        "convergence": [s.convergence.violated for s in scores],
        "camera_2vp": [s.camera.two_vp_violated for s in scores],
        "camera_3vp": [s.camera.three_vp_violated for s in scores],
        "horizon": [s.horizon.violated for s in scores],
    }
    return {
        "images": len(scores),
        "fully_testable": proportion([s.fully_testable for s in scores]).to_dict(),
        "any_testable": proportion([any_testable(s) for s in scores]).to_dict(),
        # Fraction of images that fail >= 1 test (= flagged as fake), among images with >= 1 testable score.
        "flagged_among_any_testable": proportion([not s.passed for s in scores], [any_testable(s) for s in scores]).to_dict(),
        "testable": {k: proportion([n[k] is not None for n in norms]).to_dict() for k in SCORES},
        "violated_among_testable": {
            k: proportion(flags[k], [n[k] is not None for n in norms]).to_dict() for k in SCORES
        },
    }


def roc_points(fake: np.ndarray, real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.unique(np.concatenate([fake, real]))[::-1]
    fpr = [0.0] + [float(np.mean(real >= t)) for t in thresholds] + [1.0]
    tpr = [0.0] + [float(np.mean(fake >= t)) for t in thresholds] + [1.0]
    return np.array(fpr), np.array(tpr)


def compare(
    name: str,
    fake: list[int],
    real: list[int],
    norms: list[dict[str, float | None]],
    cfg: dict[str, Any],
    rng: np.random.Generator
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray, str]]]:
    fpr, boot = float(cfg["fpr"]), int(cfg["bootstrap"])
    result: dict[str, Any] = {"fake_images": len(fake), "real_images": len(real), "scores": {}}
    curves: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

    for key in (*SCORES, "combined"):
        if key == "combined":
            f = np.array([combined(norms[i]) for i in fake])
            r = np.array([combined(norms[i]) for i in real])
            entry: dict[str, Any] = {}
        else:
            f = np.array([norms[i][key] for i in fake if norms[i][key] is not None], dtype=np.float64)
            r = np.array([norms[i][key] for i in real if norms[i][key] is not None], dtype=np.float64)
            entry = {"testable_fake": len(f) / max(len(fake), 1), "testable_real": len(r) / max(len(real), 1)}

        det = detection_summary(f, r, rng, fpr=fpr, bootstrap=boot)
        result["scores"][key] = {**entry, **det.to_dict()}

        if det.auc is not None:
            curves[key] = (*roc_points(f, r), f"{key} AUC {det.auc:.2f} (n={len(f)}/{len(r)})")

        print(f"  {name:30s} {key:12s} {det}")

    return result, curves


def plot_roc(name: str, curves: dict[str, tuple[np.ndarray, np.ndarray, str]], path: Path) -> None:

    fig, ax = plt.subplots(figsize=(5.6, 5.2), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls=":")

    for key, (x, y, label) in curves.items():
        ax.step(x, y, where="post", color=COLORS[key], lw=2.4 if key == "combined" else 1.6,
                ls="--" if key == "combined" else "-", label=label)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")

    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    ax.set_xlabel("false alarm rate (real flagged)")
    ax.set_ylabel("detection rate (fake flagged)")
    ax.set_title(name, fontsize=10, loc="left")

    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sources", nargs="+", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.device is not None:
        cfg["device"] = args.device

    sources: dict[str, list[str]] = cfg["sources"]
    if args.sources is not None:
        unknown = [s for s in args.sources if s not in sources]
        if unknown:
            raise SystemExit(f"Error: unknown source(s) {unknown}; config has {list(sources)}")
        sources = {k: v for k, v in sources.items() if k in args.sources}

    items: list[Item] = []
    for name, dirs in sources.items():
        per_source = [it for d in dirs for it in load_items(name, repo_path(d))]
        items.extend(per_source[: args.limit] if args.limit is not None else per_source)

    counts = {name: sum(it.source == name for it in items) for name in sources}
    print(f"{len(items)} images: {counts}")

    run_dir = make_run_dir(repo_path(cfg["results_dir"]), args.run_name)
    pipe = Pipeline(cfg, use_cache=not args.no_cache)
    write_config(run_dir, cfg, {"image_counts": counts, "limit": args.limit, "line_cache": str(pipe.cache_dir)})

    t0 = time.time()
    for i, item in enumerate(items, start=1):
        pipe.analyze(item)
        if i % 50 == 0 or i == len(items):
            print(f"{i}/{len(items)} analyzed ({time.time() - t0:.0f}s, {sum(it.cached for it in items[:i])} from cache)")

    scores = [pipe.score(it) for it in items]
    norms = [normalized_scores(s, it.size, pipe.thresholds) for s, it in zip(scores, items)]

    rows: list[dict[str, Any]] = []
    for it, s, n in zip(items, scores, norms):
        assert it.scene_vps is not None
        rows.append({
            "source": it.source, "label": it.label, "generator": it.generator, "scene": it.scene,
            "path": str(it.path), "sha256": it.sha256, "cached": it.cached, "seconds": it.seconds,
            **{f"norm_{k}": v for k, v in n.items()}, "norm_combined": combined(n),
            **it.scene_vps.to_dict(), **s.to_dict(),
        })

    write_csv(run_dir / "per_image.csv", rows)

    by_source = {name: [i for i, it in enumerate(items) if it.source == name] for name in sources}
    summary: dict[str, Any] = {
        "thresholds": pipe.thresholds.to_dict(),
        "sources": {name: source_summary([scores[i] for i in idx], [norms[i] for i in idx]) for name, idx in by_source.items()},
        "comparisons": {},
    }

    print("\nPer source: flagged (fails >= 1 test) among images with >= 1 testable score")
    for name, s in summary["sources"].items():
        flagged = s["flagged_among_any_testable"]
        print(f"{name:20s} flagged {flagged['successes']}/{flagged['total']} "
              f"({100 * (flagged['rate'] or 0):.1f}%), fully testable {100 * (s['fully_testable']['rate'] or 0):.0f}%")

    print("\nComparisons")
    rng = np.random.default_rng(int(cfg["seed"]))
    for comp in cfg["comparisons"]:
        if comp["fake"] not in by_source or comp["real"] not in by_source:
            continue
        result, curves = compare(comp["name"], by_source[comp["fake"]], by_source[comp["real"]], norms, cfg, rng)
        summary["comparisons"][comp["name"]] = {"fake": comp["fake"], "real": comp["real"], **result}
        plot_roc(f"{comp['name']}  ({comp['fake']} vs {comp['real']})", curves, run_dir / f"roc_{comp['name']}.png")

    write_json(run_dir / "summary.json", summary)

    gallery = run_dir / "gallery"
    gallery.mkdir()
    g = cfg["gallery"]

    for name, idx in by_source.items():
        flagged = [i for i in idx if not scores[i].passed and any_testable(scores[i])]
        passed = [i for i in idx if scores[i].passed and scores[i].fully_testable]
        chosen = [
            ("flagged", i) for i in flagged[: int(g["flagged_per_source"])]
        ] + [
            ("passed", i) for i in passed[: int(g["passed_per_source"])]
        ]
        for kind, i in chosen:
            it = items[i]
            if it.scene_vps is None:
                raise ValueError(f"Scene VPs not available for {it.path}")

            image = prepare(load_rgb(it.path), pipe.preprocess).image
            fig = render_overlay(image, it.segments, it.scene_vps.selected, scores[i], title=f"{kind}: {name}/{it.path.stem}")
            fig.savefig(gallery / f"{name}_{kind}_{it.path.stem}.png", dpi=70)
            plt.close(fig)

    print(f"\nResults: {run_dir}")


if __name__ == "__main__":
    main()
