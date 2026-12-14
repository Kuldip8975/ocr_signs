"""Validate and store uploaded images without trusting names, sizes, or contents."""

import re
import warnings
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image

from roadsign_ocr.config import SUPPORTED_IMAGE_EXTENSIONS

_CHUNK_BYTES = 1024 * 1024
_MAX_PATH_LENGTH = 150
_UNSAFE_CHARACTERS = re.compile(r'[<>:"|?*\x00-\x1f\x7f]')
_WINDOWS_DEVICE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


class UploadError(ValueError):
    """An upload was refused; ``status`` is the HTTP status that explains why."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def safe_relative_path(name: str) -> PurePosixPath:
    """Return a client-supplied path only if it stays in its folder on any system."""

    parts = name.replace("\\", "/").split("/")
    for part in parts:
        if (
            not part
            or part.startswith(".")
            or part != part.strip()
            or part.endswith(".")
            or _UNSAFE_CHARACTERS.search(part)
            or _WINDOWS_DEVICE.fullmatch(part)
        ):
            raise UploadError(422, f"This file name cannot be used: {name!r}")
    if len(name) > _MAX_PATH_LENGTH:
        raise UploadError(422, f"This file name is too long: {name[:60]}...")
    if PurePosixPath(parts[-1]).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise UploadError(
            415, f"{parts[-1]} is not a supported image type. Use: {supported}."
        )
    return PurePosixPath(*parts)


def save_upload(
    source: BinaryIO, target: Path, name: str, max_megabytes: int, max_megapixels: int
) -> None:
    """Copy an upload to disk in chunks, enforcing the size and dimension limits."""

    remaining = max_megabytes * 1024 * 1024
    with target.open("xb") as file:
        while chunk := source.read(_CHUNK_BYTES):
            remaining -= len(chunk)
            if remaining < 0:
                raise UploadError(413, f"{name} is larger than {max_megabytes} MB.")
            file.write(chunk)
    pixels = _pixel_count(target)
    if pixels is not None and pixels > max_megapixels * 1_000_000:
        raise UploadError(413, f"{name} has more than {max_megapixels} megapixels.")


def jpeg_preview(image: np.ndarray, max_side: int = 1600) -> bytes:
    """Encode an 8-bit BGR image for a browser, which cannot show every format."""

    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError("Could not create an image preview.")
    return encoded.tobytes()


def _pixel_count(path: Path) -> int | None:
    """Read dimensions from the header, so a tiny file cannot expand to gigabytes."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path, formats=("BMP", "JPEG", "PNG", "TIFF", "WEBP")) as image:
                return image.width * image.height
    except Image.DecompressionBombError:
        return 2**63
    except (OSError, ValueError, SyntaxError):
        # Not readable as an image: the normal loader reports the exact reason.
        return None
