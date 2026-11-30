"""
Camera geometry from vanishing points incl. focal length, principal point, horizon.

Note the following which is used in the implementation:
    - A VP v is the image of a 3D direction d: v ~ K d, so d ~ K^(-1) v.
    - Two VPs of orthogonal 3D directions satisfy (v1 - p) . (v2 - p) + f^2 = 0,
        with p as the principal point. So with p known (e.g. the image center):
        f^2 = -(v1 - p) . (v2 - p).
    - For a real camera f^2 > 0. f^2 <= 0 is impossible.
    - For three VPs in mutually orthogonal directions:
        f^2 = -(vi - p) . (vj - p) for any pair. f^2 > 0 when the triangle is
        acute.
    - The horizon is the image of the plane through the camera center
        perpendicular to the vertical direction d_v: horizon ~ K^-T d_v.
"""

from __future__ import annotations

import math

import numpy as np

from geometric_detection import FloatArray, is_finite_point, normalize_h, to_euclidean

# Diagonal of a 35 mm film frame (36 x 24 mm)
FULL_FRAME_DIAGONAL_MM = math.sqrt(36.0**2 + 24.0**2)

# Relative size of a 2x2 determinant below which three VPs count as collinear.
COLLINEAR_TOLERANCE = 1e-12


class DegenerateGeometry(ValueError):
    """
    The VP configuration is invalid (e.g. collinear VPs).
    """


def focal_px_from_35mm(focal_35mm: float, image_size: tuple[int, int]) -> float:
    """
    Focal length in pixels from the EXIF 35 mm-equivalent focal length.

    f_px = f_35mm * image_diagonal_px / 43.27 mm.
    """
    if not focal_35mm > 0:
        raise ValueError(f"focal_35mm must be positive, got {focal_35mm}")
    width, height = image_size
    return focal_35mm * math.sqrt(width**2 + height**2) / FULL_FRAME_DIAGONAL_MM


def fov_degrees(focal_px: float, length_px: float) -> float:
    """
    Field of view (degrees) across `length_px` pixels.
    """
    if not focal_px > 0:
        raise ValueError(f"focal_px must be positive, got {focal_px}")
    return math.degrees(2.0 * math.atan(length_px / (2.0 * focal_px)))


class Camera:
    """
    Pinhole camera with square pixels and zero skew.
    """

    def __init__(self, focal: float, principal_point: FloatArray) -> None:

        if not (math.isfinite(focal) and focal > 0):
            raise ValueError(f"Focal must be positive and finite, got {focal}")

        pp = np.asarray(principal_point, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(pp)):
            raise ValueError(f"Principal point must be finite, got {pp}")

        self.focal = float(focal)
        self.principal_point = pp

    def matrix(self) -> FloatArray:
        """
        Return K (3, 3).
        """
        px, py = self.principal_point
        return np.array([[self.focal, 0.0, px], [0.0, self.focal, py], [0.0, 0.0, 1.0]])

    def back_project(self, points: FloatArray) -> FloatArray:
        """
        Unit 3D directions (camera frame) of homogeneous image points (3,)
        or (N, 3): d ~ K^-1 v. Works for points at infinity.
        """
        pts = np.asarray(points, dtype=np.float64)
        k_inv = np.linalg.inv(self.matrix())
        return normalize_h(pts @ k_inv.T)

    def horizon(self, vertical_vp: FloatArray) -> FloatArray:
        """
        Horizon line (a, b, c) with a^2 + b^2 = 1, from the vertical VP:
        horizon ~ K^-T K^-1 v.

        Raises DegenerateGeometry if the vertical direction is the optical axis
        (horizon at infinity).
        """

        d_v = self.back_project(vertical_vp)
        line = np.linalg.inv(self.matrix()).T @ d_v
        ab = math.sqrt(line[0]**2 + line[1]**2)
        if ab < COLLINEAR_TOLERANCE * np.linalg.norm(line):
            raise DegenerateGeometry("vertical direction is the optical axis; horizon is at infinity")

        return line / ab

    def elevation_degrees(self, vertical_vp: FloatArray, vp: FloatArray) -> float:
        """
        Angle (degrees) of the 3D direction of `vp` out of the horizontal plane.
        0 means `vp` lies on the horizon.
        """

        d_v = self.back_project(vertical_vp)
        d = self.back_project(vp)
        return math.degrees(math.asin(min(1.0, abs(float(d_v @ d)))))

    def __repr__(self) -> str:
        px, py = self.principal_point
        return f"Camera(focal={self.focal:.1f}, principal_point=({px:.1f}, {py:.1f}))"


def focal_squared(v1: FloatArray, v2: FloatArray, principal_point: FloatArray) -> float:
    """
    f^2 implied by two VPs of orthogonal directions and a principal point: -(v1 - p) . (v2 - p).
    If <= 0, no camera with this principal point fits the two VPs.

    Raises DegenerateGeometry if a VP is at infinity.
    """

    if not (is_finite_point(v1) and is_finite_point(v2)):
        raise DegenerateGeometry("VP is at infinity; f is not determined by this pair")

    p = np.asarray(principal_point, dtype=np.float64).reshape(2)
    return float(-(to_euclidean(v1) - p) @ (to_euclidean(v2) - p))


def orthocenter(v1: FloatArray, v2: FloatArray, v3: FloatArray) -> FloatArray:
    """
    Orthocenter (x, y) of three finite VPs: the principal point for 3 orthogonal VPs.

    Raises DegenerateGeometry if a VP is at infinity or the three VPs are
    almost collinear.
    """

    if not all(is_finite_point(v) for v in (v1, v2, v3)):
        raise DegenerateGeometry("VP at infinity; the orthocenter is not defined")

    a, b, c = (to_euclidean(v) for v in (v1, v2, v3))
    system = np.array([a - b, b - c])
    rhs = np.array([(a - b) @ c, (b - c) @ a])

    scale = float(np.linalg.norm(system[0]) * np.linalg.norm(system[1]))
    if scale == 0 or abs(np.linalg.det(system)) < COLLINEAR_TOLERANCE * scale:
        raise DegenerateGeometry("the three VPs are collinear")

    return np.linalg.solve(system, rhs)


def camera_from_two_vps(v1: FloatArray, v2: FloatArray, principal_point: FloatArray) -> tuple[float, Camera | None]:
    """
    Return (f^2, camera) for two orthogonal VPs and a given principal point.
    The camera is None if f^2 <= 0 (no valid camera).
    """

    f2 = focal_squared(v1, v2, principal_point)
    return f2, (Camera(math.sqrt(f2), principal_point) if f2 > 0 else None)


def camera_from_three_vps(v1: FloatArray, v2: FloatArray, v3: FloatArray) -> tuple[FloatArray, float, Camera | None]:
    """
    Return (principal point, f^2, camera) for three mutually orthogonal VPs.
    The camera is None if f^2 <= 0.
    """

    p = orthocenter(v1, v2, v3)
    f2 = focal_squared(v1, v2, p)
    return p, f2, (Camera(math.sqrt(f2), p) if f2 > 0 else None)
