"""
Standardized image preprocessing:
    1. Downscale so that the long side is `long_side` pixels (default 1024);
    2. Re-encode once as JPEG (default quality 90).

Note that resizing by `scale` multiplies the focal length in pixels by `scale`
but the aspect ratio is preserved.
"""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

DEFAULT_LONG_SIDE = 1024
DEFAULT_JPEG_QUALITY = 90


class PreprocessConfig:
    def __init__(
        self,
        *,
        long_side: int = DEFAULT_LONG_SIDE,
        jpeg_quality: int | None = DEFAULT_JPEG_QUALITY, # if none, no re-encoding is done
        allow_upscale: bool = False,
    ) -> None:
        if long_side < 16:
            raise ValueError("long_side must be >= 16")

        if jpeg_quality is not None and not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [1, 100] or None")

        self.long_side = long_side
        self.jpeg_quality = jpeg_quality
        self.allow_upscale = allow_upscale

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> PreprocessConfig:
        unknown = set(values) - {"long_side", "jpeg_quality", "allow_upscale"}
        if unknown:
            raise ValueError(f"Unknown preprocess option(s): {sorted(unknown)}")

        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "long_side": self.long_side,
            "jpeg_quality": self.jpeg_quality,
            "allow_upscale": self.allow_upscale
        }


class PreparedImage:
    """
    Result of `prepare`.

    image: (H, W, 3) RGB uint8 after resize and re-encode.
    scale: new long side / original long side (multiply focal lengths in pixels by this).
    original_size: (width, height) before preprocessing.
    """

    def __init__(self, image: NDArray[np.uint8], scale: float, original_size: tuple[int, int]) -> None:
        self.image = image
        self.scale = scale
        self.original_size = original_size

    @property
    def size(self) -> tuple[int, int]:
        return (int(self.image.shape[1]), int(self.image.shape[0]))


def as_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """
    Return (H, W, 3) RGB uint8 from (H, W) gray, (H, W, 3) RGB, or (H, W, 4)
    RGBA.
    """

    img = np.asarray(image)
    if img.dtype != np.uint8:
        raise ValueError("Image must be uint8")

    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)

    if img.ndim == 3 and img.shape[2] == 3:
        return img

    if img.ndim == 3 and img.shape[2] == 4:
        return np.ascontiguousarray(img[:, :, :3])

    raise ValueError(f"Unsupported image shape {img.shape}")


def resize_long_side(
    image: NDArray[np.uint8], long_side: int, *, allow_upscale: bool = False
) -> tuple[NDArray[np.uint8], float]:
    """
    Resize so that max(W, H) == long_side, keeping the aspect ratio. Uses area
    interpolation to downscale and cubic to upscale.

    Return (image, scale).
    """

    height, width = image.shape[:2]
    current = max(width, height)
    if current == long_side or (current < long_side and not allow_upscale):
        return image, 1.0

    scale = long_side / current
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC

    return cv2.resize(image, new_size, interpolation=interpolation), scale


def jpeg_roundtrip(image: NDArray[np.uint8], quality: int) -> NDArray[np.uint8]:
    """
    Encode an RGB image as JPEG and decode it.
    """

    buf = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.asarray(decoded.convert("RGB"))


def prepare(image: NDArray[np.uint8], config: PreprocessConfig | None = None) -> PreparedImage:
    """
    Resize to the configured long side, then JPEG re-encode.
    """

    cfg = config if config is not None else PreprocessConfig()

    rgb = as_rgb(image)
    original_size = (int(rgb.shape[1]), int(rgb.shape[0]))

    resized, scale = resize_long_side(rgb, cfg.long_side, allow_upscale=cfg.allow_upscale)
    out = jpeg_roundtrip(resized, cfg.jpeg_quality) if cfg.jpeg_quality is not None else resized

    return PreparedImage(out, scale, original_size)
