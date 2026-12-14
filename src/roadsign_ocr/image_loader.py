"""Validated, memory-conscious image loading for Windows and Ubuntu."""

from pathlib import Path

import cv2
import numpy as np

from roadsign_ocr.config import SUPPORTED_IMAGE_EXTENSIONS

_FORMAT_SIGNATURES = {
    ".bmp": lambda header: header.startswith(b"BM"),
    ".jpeg": lambda header: header.startswith(b"\xff\xd8\xff"),
    ".jpg": lambda header: header.startswith(b"\xff\xd8\xff"),
    ".png": lambda header: header.startswith(b"\x89PNG\r\n\x1a\n"),
    ".tif": lambda header: header.startswith(
        (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    ),
    ".tiff": lambda header: header.startswith(
        (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    ),
    ".webp": lambda header: (
        len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    ),
}


class ImageLoadError(ValueError):
    """Raised when a path is missing, unsupported, corrupt, or not an image."""


def load_image(path: str | Path) -> np.ndarray:
    """Load one supported image without modifying its source file.

    ``numpy.fromfile`` is used instead of ``cv2.imread`` so Unicode paths work on
    Windows. Only one image is decoded at a time, keeping batch memory bounded.
    """

    image_path = Path(path)
    if not image_path.is_file():
        raise ImageLoadError(f"Image file does not exist: {image_path}")

    extension = image_path.suffix.lower()
    if extension not in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise ImageLoadError(
            f"Unsupported image extension '{extension or '<none>'}'. "
            f"Supported extensions: {supported}."
        )

    try:
        with image_path.open("rb") as image_file:
            header = image_file.read(12)
        if not _FORMAT_SIGNATURES[extension](header):
            raise ImageLoadError(
                f"File content does not match the declared {extension} format: "
                f"{image_path}"
            )
        encoded = np.fromfile(image_path, dtype=np.uint8)
    except OSError as error:
        raise ImageLoadError(f"Could not read image file {image_path}: {error}") from error

    if encoded.size == 0:
        raise ImageLoadError(f"Image file is empty: {image_path}")

    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    except cv2.error as error:
        raise ImageLoadError(
            f"Image file is corrupt or cannot be decoded: {image_path}"
        ) from error
    if image is None or image.size == 0:
        raise ImageLoadError(f"Image file is corrupt or cannot be decoded: {image_path}")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ImageLoadError(f"Decoded image has an unsupported shape: {image.shape}")
    if image.dtype not in (np.uint8, np.uint16):
        raise ImageLoadError(f"Decoded image has an unsupported dtype: {image.dtype}")

    return image
