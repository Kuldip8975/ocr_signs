"""Independently selectable, CPU-friendly image preprocessing operations."""

from enum import Enum

import cv2
import numpy as np

from roadsign_ocr.config import PreprocessingConfig


class PreprocessingMethod(str, Enum):
    ORIGINAL = "original"
    GRAYSCALE = "grayscale"
    CLAHE = "clahe"
    DENOISE = "denoise"
    SHARPEN = "sharpen"
    ADAPTIVE_THRESHOLD = "adaptive_threshold"
    DESKEW = "deskew"
    UPSCALE = "upscale"


class PreprocessingError(ValueError):
    """Raised when an input image or preprocessing operation is invalid."""


class Preprocessor:
    """Apply one requested transform without changing the input array."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def apply(
        self, image: np.ndarray, method: PreprocessingMethod | str
    ) -> np.ndarray:
        """Return a new array containing the selected preprocessing variant."""

        if not self._is_supported_image(image):
            raise PreprocessingError(
                "Image must be a non-empty uint8/uint16 array with 1, 3, or 4 channels."
            )
        try:
            selected = PreprocessingMethod(method)
        except (ValueError, TypeError) as error:
            choices = ", ".join(item.value for item in PreprocessingMethod)
            raise PreprocessingError(
                f"Unknown preprocessing method {method!r}; choose from: {choices}."
            ) from error

        if selected is PreprocessingMethod.ORIGINAL:
            return image.copy()

        try:
            working = self._to_uint8(image)
            if selected is PreprocessingMethod.GRAYSCALE:
                return self._grayscale(working)
            if selected is PreprocessingMethod.CLAHE:
                return self._clahe(working)
            if selected is PreprocessingMethod.DENOISE:
                return self._denoise(working)
            if selected is PreprocessingMethod.SHARPEN:
                return self._sharpen(working)
            if selected is PreprocessingMethod.ADAPTIVE_THRESHOLD:
                return self._adaptive_threshold(working)
            if selected is PreprocessingMethod.DESKEW:
                return self._deskew(working)
            if selected is PreprocessingMethod.UPSCALE:
                return self._upscale(working)
        except cv2.error as error:
            raise PreprocessingError(
                f"OpenCV failed while applying '{selected.value}': {error}"
            ) from error

        raise PreprocessingError(f"Preprocessing method is not implemented: {selected}.")

    def estimate_deskew_angle(self, image: np.ndarray) -> float:
        """Estimate correction angle in degrees, or zero when no skew is detected."""

        if not self._is_supported_image(image):
            raise PreprocessingError(
                "Image must be a non-empty uint8/uint16 array with 1, 3, or 4 channels."
            )

        working = self._to_uint8(image)
        gray = self._grayscale(working)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.config.deskew_hough_threshold,
            minLineLength=self.config.deskew_min_line_length,
            maxLineGap=self.config.deskew_max_line_gap,
        )
        if lines is None:
            return 0.0

        angles: list[float] = []
        weights: list[float] = []
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = (int(value) for value in line)
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length == 0:
                continue
            line_angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(line_angle) <= self.config.deskew_max_angle:
                angles.append(-line_angle)
                weights.append(length)

        if not angles:
            return 0.0
        angle = self._weighted_median(angles, weights)
        if abs(angle) < self.config.deskew_min_angle:
            return 0.0
        return angle

    @staticmethod
    def _is_supported_image(image: object) -> bool:
        return bool(
            isinstance(image, np.ndarray)
            and image.size > 0
            and image.dtype in (np.uint8, np.uint16)
            and image.ndim in (2, 3)
            and (image.ndim == 2 or image.shape[2] in (1, 3, 4))
        )

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        if image.dtype == np.uint8:
            return image.copy()
        return np.right_shift(image, 8).astype(np.uint8)

    @staticmethod
    def _grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image.copy()
        if image.shape[2] == 1:
            return image[:, :, 0].copy()
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    def _clahe(self, image: np.ndarray) -> np.ndarray:
        config = self.config
        clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=config.clahe_tile_grid_size,
        )
        if image.ndim == 2 or image.shape[2] == 1:
            gray = self._grayscale(image)
            return clahe.apply(gray)

        has_alpha = image.shape[2] == 4
        bgr = image[:, :, :3]
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        enhanced = cv2.cvtColor(
            cv2.merge((clahe.apply(lightness), a_channel, b_channel)),
            cv2.COLOR_LAB2BGR,
        )
        if has_alpha:
            return np.dstack((enhanced, image[:, :, 3]))
        return enhanced

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        config = self.config
        if image.ndim == 2 or image.shape[2] == 1:
            gray = self._grayscale(image)
            return cv2.fastNlMeansDenoising(
                gray,
                None,
                h=config.denoise_strength,
                templateWindowSize=config.denoise_template_window_size,
                searchWindowSize=config.denoise_search_window_size,
            )

        has_alpha = image.shape[2] == 4
        denoised = cv2.fastNlMeansDenoisingColored(
            image[:, :, :3],
            None,
            h=config.denoise_color_strength,
            hColor=config.denoise_color_strength,
            templateWindowSize=config.denoise_template_window_size,
            searchWindowSize=config.denoise_search_window_size,
        )
        if has_alpha:
            return np.dstack((denoised, image[:, :, 3]))
        return denoised

    def _sharpen(self, image: np.ndarray) -> np.ndarray:
        kernel_size = self.config.sharpen_kernel_size
        blurred = cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            sigmaX=0,
        )
        sharpened = cv2.addWeighted(
            image,
            1.0 + self.config.sharpen_amount,
            blurred,
            -self.config.sharpen_amount,
            0,
        )
        if image.ndim == 3 and image.shape[2] == 4:
            sharpened[:, :, 3] = image[:, :, 3]
        return sharpened

    def _adaptive_threshold(self, image: np.ndarray) -> np.ndarray:
        gray = self._grayscale(image)
        config = self.config
        return cv2.adaptiveThreshold(
            gray,
            maxValue=config.adaptive_threshold_max_value,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=config.adaptive_threshold_block_size,
            C=config.adaptive_threshold_c,
        )

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        angle = self.estimate_deskew_angle(image)
        if angle == 0:
            return image.copy()
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        return cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _upscale(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        if min(width, height) >= self.config.upscale_trigger_min_dimension:
            return image.copy()

        scale = min(
            self.config.upscale_scale,
            self.config.upscale_max_dimension / max(width, height),
        )
        if scale <= 1:
            return image.copy()
        interpolation = {
            "linear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
            "lanczos": cv2.INTER_LANCZOS4,
        }[self.config.upscale_interpolation]
        return cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=interpolation,
        )

    @staticmethod
    def _weighted_median(values: list[float], weights: list[float]) -> float:
        order = np.argsort(values)
        sorted_values = np.asarray(values, dtype=np.float64)[order]
        sorted_weights = np.asarray(weights, dtype=np.float64)[order]
        midpoint = sorted_weights.sum() / 2.0
        index = int(np.searchsorted(np.cumsum(sorted_weights), midpoint, side="left"))
        return float(sorted_values[min(index, len(sorted_values) - 1)])
