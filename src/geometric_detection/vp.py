"""
Vanishing point estimation using seeded RANSAC over line segments, then least-squares refit.

Algorithm:
    1. Normalize coordinates: subtract the image center, divide by the half image diagonal.
        Note angles do not change under this.
    2. Sequential RANSAC, up to `max_vps` times, on the segments not yet assigned:
        - a hypothesis is the intersection of two segment lines, sampled with probability
            proportional to segment length (long segments are more reliable)
        - inlier: angle between the segment and the line from its midpoint to the VP is at most
            `inlier_angle_deg` (the same residual as the convergence score)
        - score: total length of the inliers
        - refit the best hypothesis by length-weighted least squares on its inlier lines,
            then reassign inliers, and repeat
        - a VP within `merge_angle_deg` of an earlier VP is a duplicate soits
            segments are removed.
    3. Each segment goes to the VP with the smallest angle.
    4. Drop VPs with fewer than `min_support` segments; sort by support.
    4. `find_vertical` marks the vertical VP.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from geometric_detection import (
    FloatArray,
    as_segments,
    image_center,
    is_finite_point,
    normalize_h,
    to_euclidean,
    to_homogeneous,
)

UNASSIGNED = -1

# Hypotheses are scored in chunks of this size for memory reqs.
HYPOTHESIS_CHUNK = 256

# Least-squares refit + reassignment rounds per VP.
REFIT_ROUNDS = 3

# Nominal focal length (in half-diagonals) used only to compare VP directions for merging
NOMINAL_FOCAL = 2.0


class VanishingPoints:
    """
    Vanishing points of a single image and the assignment of segments to them.

    points: (K, 3) unit-norm homogeneous VPs, sorted by support (most segments first).
    labels: (N,), one per input segment: the index of its VP in `points`, or UNASSIGNED (-1).
    vertical: index of the vertical VP in `points`. It can be None if no VP was
        identified as vertical. All other VPs are considered horizontal directions.
    """

    def __init__(self, points: FloatArray, labels: NDArray[np.int_], vertical: int | None) -> None:

        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        lab = np.asarray(labels, dtype=np.int_).reshape(-1)

        if pts.shape[0] > 0:
            pts = normalize_h(pts)

        if lab.size and (lab.min() < UNASSIGNED or lab.max() >= pts.shape[0]):
            raise ValueError(f"labels must be in [-1, {pts.shape[0] - 1}]")

        if vertical is not None and not 0 <= vertical < pts.shape[0]:
            raise ValueError(f"vertical index {vertical} out of range for {pts.shape[0]} VPs")

        self.points = pts
        self.labels = lab
        self.vertical = vertical

    @property
    def count(self) -> int:
        """
        Number of vanishing points.
        """
        return int(self.points.shape[0])

    def support(self, index: int) -> int:
        """
        Number of segments assigned to VP `index`.
        """
        return int(np.count_nonzero(self.labels == index))

    def horizontal_indices(self) -> list[int]:
        """
        Indices of the non-vertical VPs, in order of support (most first).
        """
        others = [i for i in range(self.count) if i != self.vertical]
        return sorted(others, key=lambda i: -self.support(i))

    def __repr__(self) -> str:
        return f"VanishingPoints(count={self.count}, vertical={self.vertical}, segments={self.labels.size})"


class _NormalizedSegments:
    """
    Segment data in normalized coordinates.
    We keep the center at 0, half image diagonal at 1.
    """

    def __init__(self, segments: FloatArray, image_size: tuple[int, int]) -> None:
        center = image_center(image_size)
        scale = 0.5 * math.hypot(*image_size)

        if scale <= 0:
            raise ValueError(f"Invalid image size {image_size}")

        self.transform = np.array([[1 / scale, 0, -center[0] / scale], [0, 1 / scale, -center[1] / scale], [0, 0, 1]])
        self.inverse = np.linalg.inv(self.transform)

        p1 = (segments[:, 0:2] - center) / scale
        p2 = (segments[:, 2:4] - center) / scale
        vec = p2 - p1

        self.lengths = np.linalg.norm(vec, axis=1)
        valid = self.lengths > 0

        self.directions = np.zeros_like(vec)
        self.directions[valid] = vec[valid] / self.lengths[valid, None]
        self.midpoints = to_homogeneous((p1 + p2) / 2.0)

        lines = np.cross(to_homogeneous(p1), to_homogeneous(p2))
        ab = np.linalg.norm(lines[:, 0:2], axis=1)
        self.lines = np.zeros_like(lines)
        self.lines[valid] = lines[valid] / ab[valid, None]

        self.valid = valid

    def to_pixels(self, points: FloatArray) -> FloatArray:
        """
        Normalized homogeneous VPs (K, 3) -> unit-norm pixel homogeneous VPs.
        """
        return normalize_h(points @ self.inverse.T)


def _angles_deg(data: _NormalizedSegments, index: NDArray[np.int_], vps: FloatArray) -> FloatArray:
    """
    Angle (degrees) between each segment in `index` and the line from its midpoint to each VP.

    Returns (K, M) for vps (K, 3). Undefined angles are infinity so they are never inliers.
    """

    mids = data.midpoints[index]
    dirs = data.directions[index]
    lines = np.cross(mids[None, :, :], vps[:, None, :])

    normals = lines[:, :, 0:2]
    normal_len = np.linalg.norm(normals, axis=2)

    scale = np.linalg.norm(mids, axis=1)[None, :] * np.linalg.norm(vps, axis=1)[:, None]
    ok = (normal_len > 1e-12 * scale) & data.valid[index][None, :]

    sin = np.abs(np.einsum("kmi,mi->km", normals, dirs)) / np.where(ok, normal_len, 1.0)
    angles = np.degrees(np.arcsin(np.clip(sin, 0.0, 1.0)))

    return np.where(ok, angles, np.inf)


def _fit_vp(data: _NormalizedSegments, index: NDArray[np.int_]) -> FloatArray | None:
    """
    Length-weighted least-squares VP of the lines in `index`.
    None if fewer than 2 lines.
    """

    if index.size < 2:
        return None

    lines = data.lines[index]
    weights = data.lengths[index]
    scatter = (lines * weights[:, None]).T @ lines
    _, vectors = np.linalg.eigh(scatter)

    return vectors[:, 0]


def _ransac(
    data: _NormalizedSegments, index: NDArray[np.int_], rng: np.random.Generator, iterations: int, threshold: float
) -> FloatArray | None:
    """
    Best VP hypothesis for the segments in index, or None.
    """

    weights = data.lengths[index]
    if index.size < 2 or weights.sum() <= 0:
        return None

    pairs = rng.choice(index.size, size=(iterations, 2), p=weights / weights.sum())
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    hypotheses = np.cross(data.lines[index[pairs[:, 0]]], data.lines[index[pairs[:, 1]]])

    hypotheses = hypotheses[np.linalg.norm(hypotheses, axis=1) > 1e-9]
    if hypotheses.shape[0] == 0:
        return None

    hypotheses = normalize_h(hypotheses)

    best_score = -1.0
    best: FloatArray | None = None
    for start in range(0, hypotheses.shape[0], HYPOTHESIS_CHUNK):
        chunk = hypotheses[start : start + HYPOTHESIS_CHUNK]

        inliers = _angles_deg(data, index, chunk) <= threshold
        scores = inliers @ weights
        k = int(np.argmax(scores))

        if scores[k] > best_score:
            best_score = float(scores[k])
            best = chunk[k]

    return best


def _refine(
    data: _NormalizedSegments, index: NDArray[np.int_], vp: FloatArray, threshold: float
) -> tuple[FloatArray, NDArray[np.int_]]:
    """
    Least-squares refit and inlier reassignment.
    Returns (vp, inlier indices).
    """

    inliers = index[_angles_deg(data, index, vp[None, :])[0] <= threshold]

    for _ in range(REFIT_ROUNDS):
        refit = _fit_vp(data, inliers)
        if refit is None:
            break

        new_inliers = index[_angles_deg(data, index, refit[None, :])[0] <= threshold]
        if new_inliers.size < inliers.size:
            break

        vp, inliers = refit, new_inliers

    return vp, inliers


def _direction_angle_deg(v1: FloatArray, v2: FloatArray) -> float:
    """
    Angle between the 3D directions of two normalized VPs.
    """

    d1 = normalize_h(np.array([v1[0] / NOMINAL_FOCAL, v1[1] / NOMINAL_FOCAL, v1[2]]))
    d2 = normalize_h(np.array([v2[0] / NOMINAL_FOCAL, v2[1] / NOMINAL_FOCAL, v2[2]]))

    return math.degrees(math.acos(min(1.0, abs(float(d1 @ d2)))))


def estimate_vps(
    segments: FloatArray,
    image_size: tuple[int, int],
    rng: np.random.Generator,
    *,
    max_vps: int = 3,
    inlier_angle_deg: float = 2.0,
    min_support: int = 10,
    iterations: int = 1000,
    merge_angle_deg: float = 3.0,
    vertical_max_angle_deg: float = 20.0,
    vertical_min_distance: float = 1.0,
) -> VanishingPoints:
    """
    Find up to `max_vps` vanishing points using sequential RANSAC, then refit each on its inliers.

    Args:
        segments: (N, 4) segments.
        image_size: (width, height).
        rng: the random generator to use.
        max_vps: maximum number of VPs.
        inlier_angle_deg: a segment is considered an inlier of a VP if the angle
            between the segment and the line from its midpoint to the VP is at
            most this.
        min_support: drop VPs with fewer inlier segments.
        iterations: RANSAC hypotheses per VP.
        merge_angle_deg: a new VP this close to an earlier one is a duplicate.
        vertical_max_angle_deg, vertical_min_distance: see `find_vertical`.

    Returns:
        VanishingPoints with `vertical` set by `find_vertical`.
    """
    s = as_segments(segments)
    n = s.shape[0]
    if n == 0:
        return VanishingPoints(np.zeros((0, 3)), np.zeros(0, dtype=np.int_), None)

    if max_vps < 1 or min_support < 2 or iterations < 1 or inlier_angle_deg <= 0:
        raise ValueError("max_vps >= 1, min_support >= 2, iterations >= 1, inlier_angle_deg > 0 are required")

    data = _NormalizedSegments(s, image_size)
    remaining = data.valid.copy()
    found: list[FloatArray] = []

    for _ in range(2 * max_vps):
        if len(found) >= max_vps or int(remaining.sum()) < min_support:
            break

        index = np.flatnonzero(remaining)
        hypothesis = _ransac(data, index, rng, iterations, inlier_angle_deg)
        if hypothesis is None:
            break

        vp, inliers = _refine(data, index, hypothesis, inlier_angle_deg)
        if inliers.size < min_support:
            break

        remaining[inliers] = False
        if any(_direction_angle_deg(vp, other) < merge_angle_deg for other in found):
            continue

        found.append(vp)

    if not found:
        return VanishingPoints(np.zeros((0, 3)), np.full(n, UNASSIGNED, dtype=np.int_), None)

    all_index = np.arange(n)
    vps = np.array(found)

    for _ in range(2):
        angles = _angles_deg(data, all_index, vps)
        nearest = np.argmin(angles, axis=0)
        labels = np.where(angles[nearest, all_index] <= inlier_angle_deg, nearest, UNASSIGNED)
        refits = [_fit_vp(data, np.flatnonzero(labels == k)) for k in range(vps.shape[0])]
        vps = np.array([r if r is not None else vps[k] for k, r in enumerate(refits)])

    angles = _angles_deg(data, all_index, vps)
    nearest = np.argmin(angles, axis=0)
    labels = np.where(angles[nearest, all_index] <= inlier_angle_deg, nearest, UNASSIGNED)

    counts = np.bincount(labels[labels != UNASSIGNED], minlength=vps.shape[0])
    order = [int(k) for k in np.argsort(-counts, kind="stable") if counts[k] >= min_support]
    remap = np.full(vps.shape[0], UNASSIGNED, dtype=np.int_)
    remap[order] = np.arange(len(order))
    labels = np.where(labels == UNASSIGNED, UNASSIGNED, remap[np.maximum(labels, 0)])
    if not order:
        return VanishingPoints(np.zeros((0, 3)), np.full(n, UNASSIGNED, dtype=np.int_), None)

    points = data.to_pixels(vps[order])
    vertical = find_vertical(
        points, image_size, max_angle_deg=vertical_max_angle_deg, min_distance=vertical_min_distance
    )

    return VanishingPoints(points, labels, vertical)


def find_vertical(
    points: FloatArray,
    image_size: tuple[int, int],
    *,
    max_angle_deg: float = 20.0,
    min_distance: float = 1.0,
) -> int | None:
    """
    Return the index of the VP that best matches the image's vertical direction,
    or None. The VP whose direction from the image center is closest to the
    image y-axis, if that angle is below `max_angle_deg` and the VP is at least
    `min_distance` half-diagonals from the image center.
    """

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    center = image_center(image_size)
    half_diag = 0.5 * math.hypot(*image_size)

    best = None
    best_angle = max_angle_deg
    for i, p in enumerate(pts):
        if is_finite_point(p):
            direction = to_euclidean(p) - center
            if np.linalg.norm(direction) < min_distance * half_diag:
                continue

        else:
            direction = p[0:2]

        norm = float(np.linalg.norm(direction))
        if norm == 0:
            continue

        angle = math.degrees(math.acos(min(1.0, abs(float(direction[1])) / norm)))
        if angle <= best_angle:
            best, best_angle = i, angle

    return best
