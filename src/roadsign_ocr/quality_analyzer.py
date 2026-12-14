"""Image quality metrics and configurable quality labels."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from roadsign_ocr.config import QualityThresholds
from roadsign_ocr.image_loader import ImageLoadError, load_image


class ImageQuality(str, Enum):
    GOOD = "GOOD"
    MODERATE = "MODERATE"
    BLURRY = "BLURRY"
    LOW_RESOLUTION = "LOW_RESOLUTION"
    DARK = "DARK"
    INVALID = "INVALID"


@dataclass(frozen=True)
class QualityReport:
    image_quality: ImageQuality
    width: int | None
    height: int | None
    brightness: float | None
    contrast: float | None
    blur_score: float | None
    issues: tuple[str, ...] = ()
    source: str | None = None
    error: str | None = None


class QualityAnalyzer:
    """Calculate dimensions, mean brightness, contrast, and blur for an image."""

    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def analyze_file(self, path: str | Path) -> QualityReport:
        """Load and analyze a file, reporting invalid input rather than hiding it."""

        image_path = Path(path)
        try:
            image = load_image(image_path)
        except ImageLoadError as error:
            return self._invalid_report(source=str(image_path), error=str(error))
        return self.analyze(image, source=str(image_path))

    def analyze(
        self, image: np.ndarray | None, source: str | None = None
    ) -> QualityReport:
        """Analyze a decoded image; malformed arrays receive the INVALID label."""

        if not self._is_supported_image_array(image):
            return self._invalid_report(
                source=source,
                error="Image must be a non-empty uint8/uint16 array with 1, 3, or 4 channels.",
            )
        assert image is not None

        height, width = image.shape[:2]
        if image.ndim == 2 or image.shape[2] == 1:
            gray = image if image.ndim == 2 else image[:, :, 0]
        elif image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        if gray.dtype == np.uint16:
            gray = np.right_shift(gray, 8).astype(np.uint8)

        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        thresholds = self.thresholds

        issues: list[str] = []
        if width < thresholds.min_width or height < thresholds.min_height:
            issues.append(ImageQuality.LOW_RESOLUTION.value)
        if brightness < thresholds.dark_brightness:
            issues.append(ImageQuality.DARK.value)
        if blur_score < thresholds.blurry_laplacian_variance:
            issues.append(ImageQuality.BLURRY.value)
        if contrast < thresholds.low_contrast_stddev:
            issues.append("LOW_CONTRAST")

        if ImageQuality.LOW_RESOLUTION.value in issues:
            label = ImageQuality.LOW_RESOLUTION
        elif ImageQuality.DARK.value in issues:
            label = ImageQuality.DARK
        elif ImageQuality.BLURRY.value in issues:
            label = ImageQuality.BLURRY
        elif (
            blur_score < thresholds.good_laplacian_variance
            or brightness < thresholds.good_brightness
            or contrast < thresholds.good_contrast_stddev
        ):
            label = ImageQuality.MODERATE
        else:
            label = ImageQuality.GOOD

        return QualityReport(
            image_quality=label,
            width=width,
            height=height,
            brightness=brightness,
            contrast=contrast,
            blur_score=blur_score,
            issues=tuple(issues),
            source=source,
        )

    @staticmethod
    def _is_supported_image_array(image: np.ndarray | None) -> bool:
        return bool(
            image is not None
            and isinstance(image, np.ndarray)
            and image.size > 0
            and image.dtype in (np.uint8, np.uint16)
            and image.ndim in (2, 3)
            and (image.ndim == 2 or image.shape[2] in (1, 3, 4))
        )

    @staticmethod
    def _invalid_report(source: str | None, error: str) -> QualityReport:
        return QualityReport(
            image_quality=ImageQuality.INVALID,
            width=None,
            height=None,
            brightness=None,
            contrast=None,
            blur_score=None,
            source=source,
            error=error,
        )
