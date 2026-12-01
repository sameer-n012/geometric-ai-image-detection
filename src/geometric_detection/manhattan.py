"""
Selection of the VPs that the camera / horizon scores use + a joint Manhattan-frame fit.

Problem: the scores assume their VPs belong to orthogonal 3D directions, but 3
strongest free VPs are not always orthogonal.

Selection modes (estimate_scene_vps):
  - "strongest": the free VPs (old behaviour).
  - "valid_pair": among the free horizontal VPs, the pair with the most segments that is a valid
    orthogonal pair by itself (finite, well-conditioned, f^2 > 0, f in range; no vertical involved).
  - "frame": the free VPs nearest to the two horizontal directions of the joint Manhattan frame.

fit_manhattan: three mutually orthogonal directions + f (principal point = center), in normalized
    coordinates. For each f on a log grid, 3-segment hypotheses:
        segments a, b -> VP v1 -> d1 = K^-1 v1;
        segment c -> plane normal n_c = K^T l_c;
        d2 = d1 x n_c; d3 = d1 x d2,
    scored by the total length of segments within `inlier_angle_deg` of the nearest frame VP.
    Then least squares on [rotation, f] and reassignment.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from geometric_detection import FloatArray, as_segments, image_center, normalize_h
from geometric_detection.camera import Camera, camera_from_two_vps
from geometric_detection.scores import Thresholds, _is_usable_vp, sign_margin
from geometric_detection.vp import (
    UNASSIGNED,
    VERTICAL_MAX_ANGLE_DEG,
    VERTICAL_MIN_DISTANCE,
    VanishingPoints,
    _angles_deg,
    _NormalizedSegments,
    estimate_vps,
    is_vertical_candidate,
)

SELECTION_MODES = ("strongest", "valid_pair", "frame")

HYPOTHESIS_CHUNK = 128


class ManhattanFrame:
    """
    Result of `fit_manhattan`.

    focal: focal length in pixels (principal point = image center).
    directions: (3, 3), row k = unit 3D direction k in the camera frame.
    points: (3, 3), row k = unit homogeneous pixel VP of direction k.
    labels: (N,), per segment: direction index 0..2, or UNASSIGNED (-1).
    vertical: index of the vertical direction (largest camera-y component).
    support: number of segments per direction.
    focal_at_bound: True if f ended within 1 % of the search range limits.
    """

    def __init__(
        self,
        focal: float,
        directions: FloatArray,
        points: FloatArray,
        labels: NDArray[np.int_],
        vertical: int,
        focal_at_bound: bool,
        image_size: tuple[int, int],
    ) -> None:
        self.focal = focal
        self.directions = directions
        self.points = points
        self.labels = labels
        self.vertical = vertical
        self.support = [int(np.count_nonzero(labels == k)) for k in range(3)]
        self.focal_at_bound = focal_at_bound
        self.image_size = image_size

    def camera(self) -> Camera:
        return Camera(self.focal, image_center(self.image_size))

    def to_dict(self) -> dict[str, Any]:
        return {
            "manhattan_focal_px": self.focal,
            "manhattan_focal_at_bound": self.focal_at_bound,
            "manhattan_support": "/".join(str(s) for s in self.support),
        }

    def __repr__(self) -> str:
        return f"ManhattanFrame(focal={self.focal:.1f}, vertical={self.vertical}, support={self.support})"


def _frame_vps(directions: FloatArray, focal_n: float) -> FloatArray:
    """
    Normalized homogeneous VPs (..., 3) of directions (..., 3) for
    K = diag(f, f, 1) (pp at 0).
    """
    return np.stack([focal_n * directions[..., 0], focal_n * directions[..., 1], directions[..., 2]], axis=-1)


def _assign(data: _NormalizedSegments, index: NDArray[np.int_], vps: FloatArray, threshold: float) -> NDArray[np.int_]:
    """
    Label (0..K-1 or UNASSIGNED) of each segment in `index`: nearest VP if
    within `threshold` degrees.
    """
    angles = _angles_deg(data, index, vps)
    nearest = np.argmin(angles, axis=0)
    return np.where(angles[nearest, np.arange(index.size)] <= threshold, nearest, UNASSIGNED)


def _hypotheses(
    data: _NormalizedSegments, index: NDArray[np.int_], focal_n: float, count: int, rng: np.random.Generator
) -> FloatArray:
    """
    Up to `count` frame hypotheses (H, 3, 3) (rows = unit directions) for one focal length.
    """

    weights = data.lengths[index]
    p = weights / weights.sum()
    a, b, c = (index[rng.choice(index.size, size=count, p=p)] for _ in range(3))

    keep = (a != b) & (a != c) & (b != c)
    a, b, c = a[keep], b[keep], c[keep]

    v1 = np.cross(data.lines[a], data.lines[b])
    d1 = np.stack([v1[:, 0] / focal_n, v1[:, 1] / focal_n, v1[:, 2]], axis=1)
    lc = data.lines[c]
    n_c = np.stack([focal_n * lc[:, 0], focal_n * lc[:, 1], lc[:, 2]], axis=1)  # K^T l
    d2 = np.cross(d1, n_c)

    ok = (np.linalg.norm(d1, axis=1) > 1e-9) & (np.linalg.norm(d2, axis=1) > 1e-9 * np.linalg.norm(d1, axis=1))

    d1 = normalize_h(d1[ok])
    d2 = normalize_h(d2[ok])
    d3 = np.cross(d1, d2)

    return np.stack([d1, d2, d3], axis=1)


def _segment_sines(
    data: _NormalizedSegments, index: NDArray[np.int_], labels: NDArray[np.int_], vps: FloatArray
) -> FloatArray:
    """
    sin(...) between each assigned segment and the line from its midpoint to its VP.
    """

    mids = data.midpoints[index]
    dirs = data.directions[index]

    out = np.zeros(index.size)
    for k in range(vps.shape[0]):
        sel = labels == k
        if not np.any(sel):
            continue

        lines = np.cross(mids[sel], vps[k])
        normals = lines[:, 0:2]
        norm = np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        out[sel] = np.sum(normals * dirs[sel], axis=1) / norm

    return out[labels != UNASSIGNED]


def fit_manhattan(
    segments: FloatArray,
    image_size: tuple[int, int],
    rng: np.random.Generator,
    *,
    inlier_angle_deg: float = 2.0,
    focal_ratio_range: tuple[float, float] = (0.3, 5.0),
    focal_steps: int = 24,
    hypotheses_per_focal: int = 200,
    refine_rounds: int = 3,
    min_segments: int = 10,
) -> ManhattanFrame | None:
    """
    Fit the Manhattan frame (3 orthogonal directions + focal length) that
    explains the most line length. None if there are fewer than `min_segments`
    usable segments or inliers.
    """

    s = as_segments(segments)
    if s.shape[0] < min_segments:
        return None

    data = _NormalizedSegments(s, image_size)

    index = np.flatnonzero(data.valid)
    if index.size < min_segments:
        return None

    half_diag = 0.5 * math.hypot(*image_size)
    to_norm = max(image_size) / half_diag
    lo, hi = focal_ratio_range
    weights = data.lengths[index]

    best_score = -1.0
    best_focal_n = 0.0
    best_dirs: FloatArray | None = None
    for ratio in np.geomspace(lo, hi, focal_steps):

        focal_n = float(ratio * to_norm)
        hyps = _hypotheses(data, index, focal_n, hypotheses_per_focal, rng)

        for start in range(0, hyps.shape[0], HYPOTHESIS_CHUNK):
            chunk = hyps[start : start + HYPOTHESIS_CHUNK]
            vps = _frame_vps(chunk, focal_n).reshape(-1, 3)
            angles = _angles_deg(data, index, vps).reshape(chunk.shape[0], 3, index.size)
            scores = (angles.min(axis=1) <= inlier_angle_deg) @ weights
            k = int(np.argmax(scores))

            if scores[k] > best_score:
                best_score, best_focal_n, best_dirs = float(scores[k]), focal_n, chunk[k]

    if best_dirs is None:
        return None

    bounds_lo = [-math.pi] * 3 + [math.log(lo * to_norm)]
    bounds_hi = [math.pi] * 3 + [math.log(hi * to_norm)]
    base = best_dirs
    log_f = math.log(best_focal_n)
    labels = _assign(data, index, _frame_vps(base, best_focal_n), inlier_angle_deg)

    def residuals(x: FloatArray, current: NDArray[np.int_], frame: FloatArray) -> FloatArray:
        directions = (Rotation.from_rotvec(x[:3]).as_matrix() @ frame.T).T
        return _segment_sines(data, index, current, _frame_vps(directions, math.exp(x[3])))

    for _ in range(refine_rounds):
        if np.count_nonzero(labels != UNASSIGNED) < min_segments:
            break

        x0 = np.array([0.0, 0.0, 0.0, min(max(log_f, bounds_lo[3]), bounds_hi[3])])

        fit = least_squares(
            lambda x: residuals(x, labels, base),
            x0,
            loss="soft_l1",
            f_scale=math.sin(math.radians(inlier_angle_deg)),
            bounds=(bounds_lo, bounds_hi),
        )

        base = normalize_h((Rotation.from_rotvec(fit.x[:3]).as_matrix() @ base.T).T)
        log_f = float(fit.x[3])
        labels = _assign(data, index, _frame_vps(base, math.exp(log_f)), inlier_angle_deg)

    if np.count_nonzero(labels != UNASSIGNED) < min_segments:
        return None

    focal_n = math.exp(log_f)
    all_labels = np.full(s.shape[0], UNASSIGNED, dtype=np.int_)
    all_labels[index] = labels
    points = data.to_pixels(_frame_vps(base, focal_n))
    vertical = int(np.argmax(np.abs(base[:, 1])))
    at_bound = focal_n <= 1.01 * lo * to_norm or focal_n >= 0.99 * hi * to_norm

    return ManhattanFrame(focal_n * half_diag, base, points, all_labels, vertical, at_bound, image_size)


def subset_vps(vps: VanishingPoints, keep: list[int]) -> VanishingPoints:
    """
    Keep only the VPs in `keep` and set others to UNASSIGNED.
    """

    kept = sorted(set(keep), key=lambda j: -vps.support(j))
    remap = np.full(vps.count, UNASSIGNED, dtype=np.int_)
    remap[kept] = np.arange(len(kept))

    labels = np.full_like(vps.labels, UNASSIGNED)
    assigned = vps.labels != UNASSIGNED
    labels[assigned] = remap[vps.labels[assigned]]

    vertical = None if vps.vertical is None or vps.vertical not in kept else int(remap[vps.vertical])
    points = vps.points[kept] if kept else np.zeros((0, 3))

    return VanishingPoints(points, labels, vertical)


def is_valid_pair(v1: FloatArray, v2: FloatArray, image_size: tuple[int, int], thresholds: Thresholds) -> bool:
    """
    True if two VPs form a valid, well-conditioned orthogonal pair with the principal point at the
    image center. Both should be finite, sign margin >= threshold, f^2 > 0, f in range.
    """

    if not (_is_usable_vp(v1, image_size, thresholds.max_vp_distance)
            and _is_usable_vp(v2, image_size, thresholds.max_vp_distance)):
        return False

    if sign_margin(v1, v2, image_size) < thresholds.min_sign_margin:
        return False

    _, cam = camera_from_two_vps(v1, v2, image_center(image_size))
    if cam is None:
        return False

    ratio = cam.focal / max(image_size)

    return thresholds.focal_ratio_min <= ratio <= thresholds.focal_ratio_max


def _frame_pair_angle(vps: VanishingPoints, pair: tuple[int, int], frame: ManhattanFrame) -> float:
    """
    Sum of angles between the pair's VPs and the frame's two horizontal axes.
    """

    dirs = frame.camera().back_project(vps.points[list(pair)])
    axes = frame.directions[[k for k in range(3) if k != frame.vertical]]
    ang = np.degrees(np.arccos(np.clip(np.abs(dirs @ axes.T), 0.0, 1.0)))

    return float(min(ang[0, 0] + ang[1, 1], ang[0, 1] + ang[1, 0]))


def select_valid_pair(
    vps: VanishingPoints,
    image_size: tuple[int, int],
    thresholds: Thresholds,
    frame: ManhattanFrame | None = None,
    *,
    vertical_max_angle_deg: float = VERTICAL_MAX_ANGLE_DEG,
    vertical_min_distance: float = VERTICAL_MIN_DISTANCE,
) -> tuple[VanishingPoints, bool]:
    """
    Keep the free vertical VP and one horizontal pair, chosen among the valid orthogonal pairs.
    Horizontal candidates are the non-vertical VPs with at least `min_segments_per_vp` segments
    that don't pass `vp.is_vertical_candidate` with the given limits. The pair:
      - with a frame: the valid pair closest to the frame's horizontal axes.
      - without a frame: the valid pair with the most segments.

    Returns tuple of (selected VPs, whether the chosen pair is valid).
    """

    horizontals = [
        i for i in vps.horizontal_indices()
        if vps.support(i) >= thresholds.min_segments_per_vp
        and not is_vertical_candidate(
            vps.points[i], image_size, max_angle_deg=vertical_max_angle_deg, min_distance=vertical_min_distance
        )
    ]

    pairs = sorted(combinations(horizontals, 2), key=lambda p: -(vps.support(p[0]) + vps.support(p[1])))
    valid_pairs = [p for p in pairs if is_valid_pair(vps.points[p[0]], vps.points[p[1]], image_size, thresholds)]
    if frame is not None and len(valid_pairs) > 1:
        valid_pairs.sort(key=lambda p: _frame_pair_angle(vps, p, frame))

    chosen = valid_pairs[0] if valid_pairs else None
    valid = chosen is not None
    if chosen is None:
        keep = list(pairs[0]) if pairs else horizontals[:1]
    else:
        keep = list(chosen)

    if vps.vertical is not None:
        keep.append(vps.vertical)

    return subset_vps(vps, keep), valid


def align_to_frame(vps: VanishingPoints, frame: ManhattanFrame, *, max_angle_deg: float = 15.0) -> VanishingPoints:
    """
    Keep the free vertical VP and the free horizontal VPs nearest to the frame's two
    horizontal directions.
    """

    if vps.count == 0:
        return vps

    free_dirs = frame.camera().back_project(vps.points)
    angles = np.degrees(np.arccos(np.clip(np.abs(free_dirs @ frame.directions.T), 0.0, 1.0)))
    used_free: set[int] = set() if vps.vertical is None else {vps.vertical}
    used_frame: set[int] = {frame.vertical}

    keep: list[int] = []
    for flat in np.argsort(angles, axis=None):
        j, k = (int(v) for v in np.unravel_index(flat, angles.shape))
        if angles[j, k] > max_angle_deg:
            break
        if j in used_free or k in used_frame:
            continue

        keep.append(j)
        used_free.add(j)
        used_frame.add(k)

    if vps.vertical is not None:
        keep.append(vps.vertical)

    return subset_vps(vps, keep)


class SceneVPs:
    """
    Result of `estimate_scene_vps`.

    selected: the VPs the scores use.
    free: all free VPs from vp.estimate_vps.
    frame: the joint Manhattan frame (None if too few lines).
    pair_valid: for "valid_pair", whether a valid horizontal pair was found.
    """

    def __init__(
        self, selected: VanishingPoints, free: VanishingPoints, frame: ManhattanFrame | None, pair_valid: bool | None
    ) -> None:
        self.selected = selected
        self.free = free
        self.frame = frame
        self.pair_valid = pair_valid

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"free_vps": self.free.count, "selected_vps": self.selected.count, "pair_valid": self.pair_valid}
        out.update(self.frame.to_dict() if self.frame is not None else {"manhattan_focal_px": None})
        return out


def estimate_scene_vps(
    segments: FloatArray,
    image_size: tuple[int, int],
    rng: np.random.Generator,
    *,
    mode: str = "valid_pair",
    thresholds: Thresholds | None = None,
    vp_options: dict[str, Any] | None = None,
    manhattan_options: dict[str, Any] | None = None,
    max_match_deg: float = 15.0,
) -> SceneVPs:
    """
    Free VPs + Manhattan frame + selection of the VPs for the scores (see the module docstring).
    """

    if mode not in SELECTION_MODES:
        raise ValueError(f"Unknown selection mode {mode!r}; use one of {SELECTION_MODES}")

    t = thresholds if thresholds is not None else Thresholds()
    vp_opts = vp_options or {}
    free = estimate_vps(segments, image_size, rng, **vp_opts)
    frame = fit_manhattan(segments, image_size, rng, **(manhattan_options or {}))

    if mode == "strongest":
        return SceneVPs(free, free, frame, None)

    if mode == "valid_pair":
        selected, valid = select_valid_pair(
            free, image_size, t, frame,
            vertical_max_angle_deg=float(vp_opts.get("vertical_max_angle_deg", VERTICAL_MAX_ANGLE_DEG)),
            vertical_min_distance=float(vp_opts.get("vertical_min_distance", VERTICAL_MIN_DISTANCE)),
        )
        return SceneVPs(selected, free, frame, valid)

    if frame is None:
        return SceneVPs(free, free, None, None)

    return SceneVPs(align_to_frame(free, frame, max_angle_deg=max_match_deg), free, frame, None)
