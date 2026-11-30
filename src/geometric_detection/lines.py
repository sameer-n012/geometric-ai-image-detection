"""
Line segment detection using DeepLSD.

Note that DeepLSD (through LSD) puts the image origin at the top-left corner of
the top-left pixel. We therefore subtract 0.5 to get our convention (center of
the top-left pixel = 0, 0). Measured on blurred step edges, the remaining bias
is +0.0 to +0.45 px. A constant sub-pixel shift moves all VPs by the same
amount so it changes no angle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from deeplsd.models.deeplsd_inference import DeepLSD
from numpy.typing import NDArray

from geometric_detection import FloatArray, as_segments, segment_lengths

# Segments shorter than this length in pixels are mostly noise and texture, and are dropped.
# TODO: tune this parameter in E0
DEFAULT_MIN_LENGTH = 20.0

# DeepLSD / LSD output origin is the top-left pixel corner,
# we use the pixel center.
PIXEL_CENTER_SHIFT = -0.5


def resolve_device(device: str = "auto") -> torch.device:
    """
    Return a torch device.
    Raise ValueError if the requested device is not available.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device 'cuda' requested but CUDA is not available")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device 'mps' requested but MPS is not available")
    return dev


def to_gray(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """
    Return a (H, W) grayscale image from (H, W) or (H, W, 3) RGB.
    """

    img = np.asarray(image)
    if img.dtype != np.uint8:
        raise ValueError("Image must be uint8")

    if img.ndim == 2:
        return img

    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    raise ValueError("Image must be (H, W) or (H, W, 3)")


class LineDetector:
    """
    DeepLSD line detector.

    Args:
        weights: path to the DeepLSD checkpoint (deeplsd_md.tar).
        device: "auto", "cpu", "mps", "cuda", or "cuda:N".
        grad_nfa: use the image gradient and the LSD NFA score to filter lines. DeepLSD recommends
            True for normal images and False for night / foggy / blurry images.
        filtering: filter lines with the predicted distance / angle fields: True, False, or "strict".
        merge: merge close-by collinear lines.
        grad_thresh: LSD gradient threshold.
    """

    def __init__(
        self,
        weights: Path | str,
        *,
        device: str = "auto",
        grad_nfa: bool = True,
        filtering: bool | str = True,
        merge: bool = False,
        grad_thresh: float = 3.0,
    ) -> None:

        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"DeepLSD weights not found: {weights_path}")

        self.device = resolve_device(device)
        self.conf: dict[str, Any] = {
            "detect_lines": True,
            "line_detection_params": {
                "merge": merge,
                "filtering": filtering,
                "grad_thresh": grad_thresh,
                "grad_nfa": grad_nfa,
            },
        }

        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)

        net = DeepLSD(self.conf)
        net.load_state_dict(checkpoint["model"])
        self._net = net.to(self.device).eval()

    def detect(self, image: NDArray[np.uint8], *, min_length: float = DEFAULT_MIN_LENGTH) -> FloatArray:
        """
        Detect line segments in an image.

        Args:
            image: (H, W) grayscale or (H, W, 3) RGB.
            min_length: drop segments shorter than this (pixels).

        Returns:
            Float array (N, 4), one row (x1, y1, x2, y2) per segment, in the package coordinate
            convention. N may be 0.
        """

        gray = to_gray(image)
        tensor = torch.tensor(gray, dtype=torch.float32, device=self.device)[None, None] / 255.0

        with torch.no_grad():
            out = self._net({"image": tensor})

        raw = np.asarray(out["lines"][0], dtype=np.float64)
        if raw.size == 0:
            return np.zeros((0, 4), dtype=np.float64)

        segments = raw.reshape(-1, 4) + PIXEL_CENTER_SHIFT
        return filter_short(segments, min_length)

    def __repr__(self) -> str:
        return f"LineDetector(device={self.device}, conf={self.conf['line_detection_params']})"


def filter_short(segments: FloatArray, min_length: float) -> FloatArray:
    """
    Return only the segments with length >= min_length pixels.
    """

    s = as_segments(segments)
    if min_length < 0:
        raise ValueError("min_length must be >= 0")

    return s[segment_lengths(s) >= min_length]
