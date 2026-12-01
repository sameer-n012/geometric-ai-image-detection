"""
Each image is given three scores: convergence, camera validity, horizon.
Each score has three possible results: pass, fail, or untestable.

1. Convergence: how far the segments of each VP miss it.
    Per segment: the angle between the segment and the line from its midpoint to the VP.
    Per VP: the median of these angles. Image score: the worst (largest) per-VP median, in degrees.

2. Camera validity: is there a real pinhole camera that produces these VPs?
    - 2-VP test: assume the principal point is the image center and two VPs are orthogonal
        (the two strongest horizontal VPs given; or one horizontal VP and the vertical VP).
        f^2 = -(v1 - c) . (v2 - c). Fail if f^2 <= 0 or f / max(W, H) is outside a reasonable range.
        A crop moves the principal point away from the center, so this test is not crop-robust.
    - 3-VP test: vertical VP + two horizontal VPs, assumed mutually orthogonal. The principal point is
        the orthocenter of the VP triangle. Fail if f^2 <= 0 (obtuse triangle) or the principal point
        is outside the image.
    - Conditioning: the sign of f^2 = -(v1 - c) . (v2 - c) flips when the closer VP crosses the line
        through c perpendicular to the direction of the farther VP. If the distance of the nearer
        from the line is below `min_sign_margin`, VP position noise decides the result, so the
        test is untestable.

3. Horizon: do the horizontal VPs lie on the horizon given by the vertical VP?
   - Calibrated test: camera from the 2-VP test on two horizontal VPs. For each horizontal VP,
     its elevation angle out of the horizontal plane and score = the largest elevation.
   - Farid's collinearity test, if >= 3 horizontal VPs: no vertical VP needed. Directions from a
     nominal camera (f = image diagonal, principal point = center), fit the best common plane,
     and score = largest angle of a VP out of that plane.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

import numpy as np

from geometric_detection import (
    FloatArray,
    as_segments,
    image_center,
    is_finite_point,
    segment_midpoints,
    segment_vectors,
    to_euclidean,
    to_homogeneous,
)
from geometric_detection.camera import Camera, DegenerateGeometry, camera_from_three_vps, camera_from_two_vps
from geometric_detection.vp import VanishingPoints


class Untestable(StrEnum):
    TOO_FEW_LINES = "too_few_lines"
    TOO_FEW_VPS = "too_few_vps"
    NO_VERTICAL_VP = "no_vertical_vp"
    VP_AT_INFINITY = "vp_at_infinity"
    DEGENERATE_VPS = "degenerate_vps"
    NO_CAMERA = "no_camera"
    ILL_CONDITIONED = "ill_conditioned"


class Thresholds:

    def __init__(
        self,
        *,
        min_segments_per_vp: int = 10,
        max_vp_distance: float = 50.0,
        convergence_deg: float = 1.0,
        focal_ratio_min: float = 0.3,
        focal_ratio_max: float = 5.0,
        horizon_deg: float = 2.0,
        min_sign_margin: float = 0.05,
    ) -> None:

        # A VP is used only if at least this many segments are assigned to it.
        self.min_segments_per_vp = min_segments_per_vp

        # Camera tests treat a VP farther than this from the image center as at infinity.
        # f and the orthocenter become unstable for far VPs.
        # Given in units of the half image diagonal
        self.max_vp_distance = max_vp_distance

        # Convergence fails if the worst per-VP median angle is above this in degrees.
        self.convergence_deg = convergence_deg

        # 2-VP camera test fails if f / max(W, H) is outside [min, max].
        self.focal_ratio_min = focal_ratio_min
        self.focal_ratio_max = focal_ratio_max

        # Horizon fails if a horizontal VP is more than this many degrees out of the horizon.
        self.horizon_deg = horizon_deg

        # Camera tests are untestable if the sign margin of a VP pair is below this.
        # Given in units of the half image diagonal
        self.min_sign_margin = min_sign_margin

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_segments_per_vp": self.min_segments_per_vp,
            "max_vp_distance": self.max_vp_distance,
            "convergence_deg": self.convergence_deg,
            "focal_ratio_min": self.focal_ratio_min,
            "focal_ratio_max": self.focal_ratio_max,
            "horizon_deg": self.horizon_deg,
            "min_sign_margin": self.min_sign_margin,
        }


def segment_vp_angles(segments: FloatArray, vp: FloatArray) -> FloatArray:
    """
    Angle between each segment and the line from its midpoint to `vp`.
    Works for a VP at infinity. NaN where the angle is not defined.
    """

    s = as_segments(segments)
    if s.shape[0] == 0:
        return np.zeros(0)

    mids = to_homogeneous(segment_midpoints(s))
    v = np.asarray(vp, dtype=np.float64).reshape(3)
    lines = np.cross(mids, v) # line through each midpoint and the VP

    normals = lines[:, 0:2]
    normal_len = np.linalg.norm(normals, axis=1)

    vec = segment_vectors(s)
    seg_len = np.linalg.norm(vec, axis=1)
    scale = np.linalg.norm(mids, axis=1) * np.linalg.norm(v)
    valid = (seg_len > 0) & (normal_len > 1e-12 * scale)

    angles = np.full(s.shape[0], np.nan)
    sin = np.abs(np.sum(normals[valid] * vec[valid], axis=1)) / (normal_len[valid] * seg_len[valid])
    angles[valid] = np.degrees(np.arcsin(np.clip(sin, 0.0, 1.0)))

    return angles


def _is_usable_vp(vp: FloatArray, image_size: tuple[int, int], max_distance: float) -> bool:
    """
    True if the VP is finite and within `max_distance` half-diagonals of the image center.
    """

    if not is_finite_point(vp):
        return False
    half_diag = 0.5 * math.hypot(*image_size)

    return float(np.linalg.norm(to_euclidean(vp) - image_center(image_size))) <= max_distance * half_diag


def sign_margin(v1: FloatArray, v2: FloatArray, image_size: tuple[int, int]) -> float:
    """
    Distance of the nearer VP from the line through the image center perpendicular to the direction
    of the farther VP, in half image diagonals. Both VPs must be finite.
    """

    center = image_center(image_size)
    a = to_euclidean(v1) - center
    b = to_euclidean(v2) - center
    near, far = (a, b) if np.linalg.norm(a) <= np.linalg.norm(b) else (b, a)

    far_len = float(np.linalg.norm(far))
    if far_len == 0:
        return 0.0

    return abs(float(near @ far)) / far_len / (0.5 * math.hypot(*image_size))


class ConvergenceResult:
    """
    Convergence result. The `score_deg` is None when the test is untestable.
    """

    def __init__(
        self,
        per_vp_median_deg: dict[int, float],
        per_vp_count: dict[int, int],
        score_deg: float | None,
        violated: bool,
        untestable: Untestable | None,
    ) -> None:
        self.per_vp_median_deg = per_vp_median_deg
        self.per_vp_count = per_vp_count
        self.score_deg = score_deg
        self.violated = violated
        self.untestable = untestable


class CameraValidityResult:
    """
    Camera validity result.
    """

    def __init__(self) -> None:
        self.two_vp_pair: tuple[int, int] | None = None
        self.two_vp_focal_squared: float | None = None
        self.two_vp_focal_ratio: float | None = None
        self.two_vp_violated = False
        self.two_vp_untestable: Untestable | None = None
        self.two_vp_camera: Camera | None = None
        self.three_vp_principal_point: FloatArray | None = None
        self.three_vp_focal_squared: float | None = None
        self.three_vp_pp_offset: float | None = None
        self.three_vp_inside: bool | None = None
        self.three_vp_violated = False
        self.three_vp_untestable: Untestable | None = None
        self.three_vp_camera: Camera | None = None

    @property
    def untestable(self) -> Untestable | None:
        if self.two_vp_untestable is not None and self.three_vp_untestable is not None:
            return self.two_vp_untestable
        return None

    @property
    def violated(self) -> bool:
        return self.two_vp_violated or self.three_vp_violated


class HorizonResult:
    """
    Horizon result. `score_deg` is None when the test is untestable.
    """

    def __init__(self) -> None:

        # VP index -> elevation angle out of the horizon mapping for horizontal VPs.
        self.elevations_deg: dict[int, float] = {}
        self.score_deg: float | None = None

        # Farid collinearity angle (degrees) for >= 3 horizontal VPs, else None.
        self.collinearity_deg: float | None = None

        # Horizon from the vertical VP and the 2-VP camera (a, b, c), for drawing.
        self.predicted_horizon: FloatArray | None = None

        # Line through the two strongest horizontal VPs (a, b, c), for drawing.
        self.measured_horizon: FloatArray | None = None
        self.violated = False
        self.untestable: Untestable | None = None


class ImageScores:
    """
    Total Result.
    """

    def __init__(
        self,
        image_size: tuple[int, int],
        segment_count: int,
        vp_count: int,
        convergence: ConvergenceResult,
        camera: CameraValidityResult,
        horizon: HorizonResult,
        thresholds: Thresholds,
    ) -> None:
        self.image_size = image_size
        self.segment_count = segment_count
        self.vp_count = vp_count
        self.convergence = convergence
        self.camera = camera
        self.horizon = horizon
        self.thresholds = thresholds

    @property
    def fully_testable(self) -> bool:
        return (
            self.convergence.untestable is None
            and self.camera.untestable is None
            and self.horizon.untestable is None
        )

    @property
    def passed(self) -> bool:
        return not (self.convergence.violated or self.camera.violated or self.horizon.violated)

    def to_dict(self) -> dict[str, Any]:
        c, k, h = self.convergence, self.camera, self.horizon
        pp = k.three_vp_principal_point

        def reason(r: Untestable | None) -> str:
            return "" if r is None else str(r)

        return {
            "width": self.image_size[0],
            "height": self.image_size[1],
            "segments": self.segment_count,
            "vps": self.vp_count,
            "convergence_deg": c.score_deg,
            "convergence_violated": c.violated,
            "convergence_untestable": reason(c.untestable),
            "two_vp_focal_squared": k.two_vp_focal_squared,
            "two_vp_focal_px": None if k.two_vp_camera is None else k.two_vp_camera.focal,
            "two_vp_focal_ratio": k.two_vp_focal_ratio,
            "two_vp_violated": k.two_vp_violated,
            "two_vp_untestable": reason(k.two_vp_untestable),
            "three_vp_pp_x": None if pp is None else float(pp[0]),
            "three_vp_pp_y": None if pp is None else float(pp[1]),
            "three_vp_focal_px": None if k.three_vp_camera is None else k.three_vp_camera.focal,
            "three_vp_focal_squared": k.three_vp_focal_squared,
            "three_vp_pp_offset": k.three_vp_pp_offset,
            "three_vp_violated": k.three_vp_violated,
            "three_vp_untestable": reason(k.three_vp_untestable),
            "horizon_deg": h.score_deg,
            "horizon_collinearity_deg": h.collinearity_deg,
            "horizon_violated": h.violated,
            "horizon_untestable": reason(h.untestable),
            "fully_testable": self.fully_testable,
            "passed": self.passed,
        }


def _eligible_vps(vps: VanishingPoints, min_segments: int) -> list[int]:
    """
    Return the indices of the VPs that have at least `min_segments` assigned to them.
    """

    return [i for i in range(vps.count) if vps.support(i) >= min_segments]


def convergence_score(segments: FloatArray, vps: VanishingPoints, thresholds: Thresholds) -> ConvergenceResult:
    """
    Return the convergence score of the VPs given the segments.
    """

    s = as_segments(segments)
    if s.shape[0] != vps.labels.size:
        raise ValueError(f"{s.shape[0]} segments but {vps.labels.size} labels")
    if s.shape[0] < thresholds.min_segments_per_vp:
        return ConvergenceResult({}, {}, None, False, Untestable.TOO_FEW_LINES)

    eligible = _eligible_vps(vps, thresholds.min_segments_per_vp)
    if not eligible:
        return ConvergenceResult({}, {}, None, False, Untestable.TOO_FEW_VPS)

    medians: dict[int, float] = {}
    counts: dict[int, int] = {}
    for i in eligible:
        angles = segment_vp_angles(s[vps.labels == i], vps.points[i])
        angles = angles[~np.isnan(angles)]
        counts[i] = int(angles.size)

        if angles.size >= thresholds.min_segments_per_vp:
            medians[i] = float(np.median(angles))

    if not medians:
        return ConvergenceResult({}, counts, None, False, Untestable.TOO_FEW_VPS)

    score = max(medians.values())

    return ConvergenceResult(medians, counts, score, score > thresholds.convergence_deg, None)


def camera_validity_score(
    vps: VanishingPoints, image_size: tuple[int, int], thresholds: Thresholds
) -> CameraValidityResult:
    """
    Return the camera validity score of the VPs given the image size and thresholds.
    """

    result = CameraValidityResult()
    width, height = image_size
    center = image_center(image_size)

    eligible = set(_eligible_vps(vps, thresholds.min_segments_per_vp))
    horizontals = [i for i in vps.horizontal_indices() if i in eligible]
    vertical = vps.vertical if vps.vertical in eligible else None

    def usable(i: int) -> bool:
        return _is_usable_vp(vps.points[i], image_size, thresholds.max_vp_distance)

    # 2 VP test
    if len(horizontals) >= 2:
        pair: tuple[int, int] | None = (horizontals[0], horizontals[1])
    elif len(horizontals) == 1 and vertical is not None:
        pair = (horizontals[0], vertical)
    else:
        pair = None

    if pair is None:
        result.two_vp_untestable = Untestable.TOO_FEW_VPS
    elif not (usable(pair[0]) and usable(pair[1])):
        result.two_vp_pair = pair
        result.two_vp_untestable = Untestable.VP_AT_INFINITY
    elif sign_margin(vps.points[pair[0]], vps.points[pair[1]], image_size) < thresholds.min_sign_margin:
        result.two_vp_pair = pair
        result.two_vp_untestable = Untestable.ILL_CONDITIONED
    else:
        result.two_vp_pair = pair
        f2, cam = camera_from_two_vps(vps.points[pair[0]], vps.points[pair[1]], center)
        result.two_vp_focal_squared = f2
        result.two_vp_camera = cam

        if cam is None:
            result.two_vp_violated = True
        else:
            ratio = cam.focal / max(width, height)
            result.two_vp_focal_ratio = ratio
            result.two_vp_violated = not (thresholds.focal_ratio_min <= ratio <= thresholds.focal_ratio_max)

    # 3 VP test
    if vertical is None:
        result.three_vp_untestable = Untestable.NO_VERTICAL_VP
    elif len(horizontals) < 2:
        result.three_vp_untestable = Untestable.TOO_FEW_VPS
    elif not all(usable(i) for i in (horizontals[0], horizontals[1], vertical)):
        result.three_vp_untestable = Untestable.VP_AT_INFINITY
    elif any(
        sign_margin(vps.points[i], vps.points[j], image_size) < thresholds.min_sign_margin
        for i, j in ((horizontals[0], horizontals[1]), (horizontals[0], vertical), (horizontals[1], vertical))
    ):
        result.three_vp_untestable = Untestable.ILL_CONDITIONED
    else:
        try:
            pp, f2, cam = camera_from_three_vps(
                vps.points[horizontals[0]], vps.points[horizontals[1]], vps.points[vertical]
            )
        except DegenerateGeometry:
            result.three_vp_untestable = Untestable.DEGENERATE_VPS
        else:
            inside = bool(-0.5 <= pp[0] <= width - 0.5 and -0.5 <= pp[1] <= height - 0.5)
            result.three_vp_principal_point = pp
            result.three_vp_focal_squared = f2
            result.three_vp_camera = cam
            result.three_vp_inside = inside
            result.three_vp_pp_offset = float(np.linalg.norm(pp - center) / (0.5 * math.hypot(width, height)))
            result.three_vp_violated = cam is None or not inside

    return result


def horizon_score(
    vps: VanishingPoints, camera_result: CameraValidityResult, image_size: tuple[int, int], thresholds: Thresholds
) -> HorizonResult:
    """
    Return the horizon score of the VPs given the image size and thresholds.
    """
    result = HorizonResult()
    eligible = set(_eligible_vps(vps, thresholds.min_segments_per_vp))
    horizontals = [i for i in vps.horizontal_indices() if i in eligible]

    # farid collinearity
    if len(horizontals) >= 3:
        nominal = Camera(math.hypot(*image_size), image_center(image_size))
        dirs = nominal.back_project(vps.points[horizontals])
        normal = np.linalg.svd(dirs)[2][-1]  # normal of the best plane through the origin
        result.collinearity_deg = float(np.degrees(np.arcsin(np.clip(np.max(np.abs(dirs @ normal)), 0.0, 1.0))))

    if len(horizontals) >= 2:
        line = np.cross(vps.points[horizontals[0]], vps.points[horizontals[1]])
        ab = math.hypot(line[0], line[1])
        if ab > 1e-12 * float(np.linalg.norm(line)):
            result.measured_horizon = line / ab

    # calibrated horizon
    vertical = vps.vertical if vps.vertical in eligible else None
    pair = camera_result.two_vp_pair

    if vertical is None:
        result.untestable = Untestable.NO_VERTICAL_VP
    elif len(horizontals) < 2:
        result.untestable = Untestable.TOO_FEW_VPS
    elif pair is None or vertical in pair or camera_result.two_vp_camera is None:
        result.untestable = Untestable.NO_CAMERA
    else:
        cam = camera_result.two_vp_camera
        v = vps.points[vertical]

        result.elevations_deg = {i: cam.elevation_degrees(v, vps.points[i]) for i in horizontals}
        result.score_deg = max(result.elevations_deg.values())

        try:
            result.predicted_horizon = cam.horizon(v)
        except DegenerateGeometry:
            result.predicted_horizon = None  # horizon at infinity

    scores = [x for x in (result.score_deg, result.collinearity_deg) if x is not None]
    result.violated = any(x > thresholds.horizon_deg for x in scores)

    if result.collinearity_deg is not None and result.untestable is not None:
        result.untestable = None

    return result


def score_image(
    segments: FloatArray,
    vps: VanishingPoints,
    image_size: tuple[int, int],
    thresholds: Thresholds | None = None,
) -> ImageScores:
    """
    Return the convergence, camera validity, and horizon scores of the VPs given the segments and image size.
    """

    t = thresholds if thresholds is not None else Thresholds()
    s = as_segments(segments)

    convergence = convergence_score(s, vps, t)
    camera = camera_validity_score(vps, image_size, t)
    horizon = horizon_score(vps, camera, image_size, t)

    return ImageScores(image_size, int(s.shape[0]), vps.count, convergence, camera, horizon, t)
