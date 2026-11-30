"""
Visualization to check scores manually (failure gallery).

`render_overlay` draws on an image:
  - segments, colored by their VP (gray: not assigned),
  - optional thin rays from each assigned segment toward its VP (shows convergence),
  - VPs: a marker if inside the view, else an arrow at the view border toward the VP,
  - the image center (+) and the 3-VP principal point (x),
  - the predicted horizon (dashed, from vertical VP + camera) and the measured one (solid, through
    the two strongest horizontal VPs),
  - a text box with the scores and PASS / FAIL / untestable.

The view extends past the image to show VPs up to `max_vp_distance` half-diagonals from the center.

This is the only module that plots. It returns matplotlib Figures and does no file I/O: save with
`fig.savefig(path)`. It uses `matplotlib.figure.Figure` directly (no pyplot), so it works headless.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from geometric_detection import (
    FloatArray,
    as_segments,
    image_center,
    is_finite_point,
    segment_midpoints,
    to_euclidean,
)
from geometric_detection.scores import ImageScores
from geometric_detection.vp import UNASSIGNED, VanishingPoints

VP_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")
UNASSIGNED_COLOR = "#9a9a9a"
PASS_COLOR = "#2ca02c"
FAIL_COLOR = "#d62728"
UNTESTABLE_COLOR = "#7f7f7f"

Bounds = tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)


def vp_color(index: int) -> str:
    return UNASSIGNED_COLOR if index == UNASSIGNED else VP_COLORS[index % len(VP_COLORS)]


def image_bounds(image_size: tuple[int, int]) -> Bounds:
    width, height = image_size
    return (-0.5, width - 0.5, -0.5, height - 0.5)


def view_bounds(image_size: tuple[int, int], vps: VanishingPoints | None, max_vp_distance: float) -> Bounds:

    xmin, xmax, ymin, ymax = image_bounds(image_size)

    if vps is not None and max_vp_distance > 0:
        center = image_center(image_size)
        limit = max_vp_distance * 0.5 * math.hypot(*image_size)

        for point in vps.points:
            if is_finite_point(point):
                xy = to_euclidean(point)

                if np.linalg.norm(xy - center) <= limit:
                    xmin, xmax = min(xmin, xy[0]), max(xmax, xy[0])
                    ymin, ymax = min(ymin, xy[1]), max(ymax, xy[1])

    pad = 0.03 * max(xmax - xmin, ymax - ymin)

    return (xmin - pad, xmax + pad, ymin - pad, ymax + pad)


def clip_line(line: FloatArray, bounds: Bounds) -> tuple[FloatArray, FloatArray] | None:

    a, b, c = (float(x) for x in line)
    xmin, xmax, ymin, ymax = bounds

    points: list[FloatArray] = []
    if abs(b) > 1e-12:
        for x in (xmin, xmax):
            y = -(a * x + c) / b
            if ymin <= y <= ymax:
                points.append(np.array([x, y]))

    if abs(a) > 1e-12:
        for y in (ymin, ymax):
            x = -(b * y + c) / a
            if xmin <= x <= xmax:
                points.append(np.array([x, y]))

    if len(points) < 2:
        return None

    best = max(((p, q) for i, p in enumerate(points) for q in points[i + 1 :]), key=lambda pq: np.linalg.norm(pq[0] - pq[1]))

    return best


def draw_segments(ax: Axes, segments: FloatArray, labels: NDArray[np.int_] | None = None, linewidth: float = 1.5) -> None:
    s = as_segments(segments)

    for i, (x1, y1, x2, y2) in enumerate(s):
        color = UNASSIGNED_COLOR if labels is None else vp_color(int(labels[i]))
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, solid_capstyle="round")


def draw_rays(ax: Axes, segments: FloatArray, vps: VanishingPoints, bounds: Bounds) -> None:
    s = as_segments(segments)
    mids = segment_midpoints(s)

    for i, label in enumerate(vps.labels):
        if label == UNASSIGNED:
            continue

        v = vps.points[label]
        m = mids[i]
        line = np.cross(np.array([m[0], m[1], 1.0]), v)

        if math.sqrt(line[0]**2 + line[1]**2) == 0:
            continue

        if is_finite_point(v):
            end = to_euclidean(v)
        else:
            clipped = clip_line(line, bounds)
            if clipped is None:
                continue

            d = v[:2]
            end = clipped[0] if (clipped[0] - m) @ d > (clipped[1] - m) @ d else clipped[1]

        ax.plot([m[0], end[0]], [m[1], end[1]], color=vp_color(int(label)), linewidth=0.4, alpha=0.35)


def draw_vps(ax: Axes, vps: VanishingPoints, image_size: tuple[int, int], bounds: Bounds) -> None:
    xmin, xmax, ymin, ymax = bounds
    center = image_center(image_size)

    for i, point in enumerate(vps.points):
        name = f"VP{i}" + (" (vertical)" if i == vps.vertical else "") + f" n={vps.support(i)}"
        color = vp_color(i)
        if is_finite_point(point):
            xy = to_euclidean(point)

            if xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax:
                ax.plot(xy[0], xy[1], marker="o", markersize=9, color=color, markeredgecolor="white")
                right_half = xy[0] > center[0]
                ax.annotate(name, xy, xytext=(-6 if right_half else 6, 6), textcoords="offset points",
                            color=color, fontsize=8, ha="right" if right_half else "left")
                continue

            direction = xy - center
            name += " (far)"

        else:
            direction = point[:2].copy()
            name += " (infinite)"
            if direction[1] > 0 or (direction[1] == 0 and direction[0] < 0):
                direction = -direction

        norm = float(np.linalg.norm(direction))
        if norm == 0:
            continue

        direction /= norm
        reach = min(
            ((xmax if direction[0] > 0 else xmin) - center[0]) / direction[0] if direction[0] != 0 else math.inf,
            ((ymax if direction[1] > 0 else ymin) - center[1]) / direction[1] if direction[1] != 0 else math.inf,
        )
        tip = center + 0.95 * reach * direction
        tail = center + 0.80 * reach * direction

        ax.annotate("", xy=tuple(tip), xytext=tuple(tail), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})
        right_side = direction[0] > 0
        ax.annotate(name, tuple(tip), xytext=(-4 if right_side else 4, -10), textcoords="offset points",
                    color=color, fontsize=8, ha="right" if right_side else "left")


def draw_horizon(ax: Axes, line: FloatArray, bounds: Bounds, *, label: str, linestyle: str) -> None:
    clipped = clip_line(line, bounds)
    if clipped is not None:
        (x1, y1), (x2, y2) = clipped
        ax.plot([x1, x2], [y1, y2], color="#ffd400", linewidth=1.8, linestyle=linestyle, label=label)


def _status(violated: bool, untestable: object | None) -> tuple[str, str]:
    if untestable is not None:
        return f"untestable ({untestable})", UNTESTABLE_COLOR

    return ("FAIL", FAIL_COLOR) if violated else ("PASS", PASS_COLOR)


def _fmt(value: float | None, unit: str = "", digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


def score_lines(scores: ImageScores) -> list[tuple[str, str]]:

    c, k, h = scores.convergence, scores.camera, scores.horizon
    t = scores.thresholds
    conv_status, conv_color = _status(c.violated, c.untestable)
    two_status, two_color = _status(k.two_vp_violated, k.two_vp_untestable)
    three_status, three_color = _status(k.three_vp_violated, k.three_vp_untestable)
    hor_status, hor_color = _status(h.violated, h.untestable)

    return [
        (f"segments {scores.segment_count}, VPs {scores.vp_count}", "black"),
        (f"convergence {_fmt(c.score_deg, '°')} (max {t.convergence_deg}°): {conv_status}", conv_color),
        (
            f"camera 2-VP f²={_fmt(k.two_vp_focal_squared, '', 0)} f/maxdim={_fmt(k.two_vp_focal_ratio)}: {two_status}",
            two_color,
        ),
        (
            f"camera 3-VP pp offset={_fmt(k.three_vp_pp_offset)} f²={_fmt(k.three_vp_focal_squared, '', 0)}: "
            f"{three_status}",
            three_color,
        ),
        (
            f"horizon {_fmt(h.score_deg, '°')} collinearity {_fmt(h.collinearity_deg, '°')} "
            f"(max {t.horizon_deg}°): {hor_status}",
            hor_color,
        ),
    ]


def render_overlay(
    image: NDArray[np.uint8],
    segments: FloatArray,
    vps: VanishingPoints | None = None,
    scores: ImageScores | None = None,
    *,
    title: str | None = None,
    max_vp_distance: float = 3.0,
    rays: bool = True,
    width_inches: float = 10.0,
) -> Figure:

    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be (H, W) or (H, W, 3), got shape {img.shape}")

    height, width = img.shape[:2]
    image_size = (width, height)

    s = as_segments(segments)
    if vps is not None and vps.labels.size != s.shape[0]:
        raise ValueError(f"{s.shape[0]} segments but {vps.labels.size} VP labels")

    bounds = view_bounds(image_size, vps, max_vp_distance)
    xmin, xmax, ymin, ymax = bounds

    view_h = width_inches * (ymax - ymin) / (xmax - xmin)
    title_h = 0.4
    text_h = 1.3 if scores is not None else 0.0
    total_h = title_h + view_h + text_h

    fig = Figure(figsize=(width_inches, total_h))
    ax = fig.add_axes((0.0, text_h / total_h, 1.0, view_h / total_h))
    ax.set_facecolor("#202020")

    x0, x1, y0, y1 = image_bounds(image_size)

    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, extent=(x0, x1, y1, y0))
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="white", linewidth=0.8)

    if vps is not None and rays:
        draw_rays(ax, s, vps, bounds)

    draw_segments(ax, s, None if vps is None else vps.labels)

    if vps is not None:
        draw_vps(ax, vps, image_size, bounds)

    if scores is not None:
        center = image_center(image_size)
        ax.plot(center[0], center[1], marker="+", markersize=12, color="white", label="image center")

        pp = scores.camera.three_vp_principal_point
        if pp is not None and xmin <= pp[0] <= xmax and ymin <= pp[1] <= ymax:
            ax.plot(pp[0], pp[1], marker="x", markersize=10, color="#ff4fd8", label="3-VP principal point")

        if scores.horizon.predicted_horizon is not None:
            draw_horizon(ax, scores.horizon.predicted_horizon, bounds, label="horizon (vertical VP + camera)", linestyle="--")

        if scores.horizon.measured_horizon is not None:
            draw_horizon(ax, scores.horizon.measured_horizon, bounds, label="horizon (horizontal VPs)", linestyle="-")

        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", fontsize=7, framealpha=0.7)

        for row, (text, color) in enumerate(score_lines(scores)):
            y_inches = text_h - 0.25 - 0.22 * row
            fig.text(0.01, y_inches / total_h, text, color=color, fontsize=9, family="monospace")

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    if title is not None or scores is not None:
        verdict = "" if scores is None else (" PASS" if scores.passed else " FAIL")
        if scores is not None and not scores.fully_testable:
            verdict += " (not fully testable)"

        color = "black" if scores is None else (PASS_COLOR if scores.passed else FAIL_COLOR)
        fig.text(0.5, 1.0 - 0.5 * title_h / total_h, (title or "") + verdict, color=color, fontsize=11,
                 ha="center", va="center")

    return fig
