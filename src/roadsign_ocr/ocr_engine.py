"""Lazy, CPU-first PaddleOCR 3.x integration and normalized OCR results."""

import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from roadsign_ocr.config import OCRConfig
from roadsign_ocr.image_loader import ImageLoadError, load_image

logger = logging.getLogger(__name__)

BoundingBox = tuple[tuple[float, float], ...]

# PaddleOCR's own English default is the much slower PP-OCRv6 "medium" pair.
_LIGHTWEIGHT_ENGLISH_MODELS = {
    "text_detection_model_name": "PP-OCRv6_small_det",
    "text_recognition_model_name": "PP-OCRv6_small_rec",
}


class OCREngineError(RuntimeError):
    """Raised when PaddleOCR cannot be initialized or its result cannot be parsed."""


@dataclass(frozen=True)
class OCRRegion:
    """One recognized text region, with a polygon box and recognition confidence."""

    text: str
    bounding_box: BoundingBox | None
    confidence: float | None


@dataclass(frozen=True)
class OCRResult:
    """Normalized output from processing one image with an OCR engine.

    ``processing_time`` is in seconds and excludes one-time model initialization,
    which is available as ``PaddleOCREngine.initialization_time``.
    """

    image_name: str
    ocr_engine: str
    extracted_text: str
    regions: tuple[OCRRegion, ...]
    confidence: float | None
    processing_time: float
    error_info: str | None = None
    preprocessing_method: str | None = None

    @property
    def bounding_boxes(self) -> tuple[BoundingBox | None, ...]:
        return tuple(region.bounding_box for region in self.regions)

    @property
    def confidence_scores(self) -> tuple[float | None, ...]:
        return tuple(region.confidence for region in self.regions)


def parse_paddle_result(
    raw_result: Any,
    image_name: str = "<array>",
    processing_time: float = 0.0,
    preprocessing_method: str | None = None,
) -> OCRResult:
    """Normalize PaddleOCR 3.x prediction objects or their documented JSON form."""

    if raw_result is None:
        payloads: list[Any] = []
    elif isinstance(raw_result, (list, tuple)):
        payloads = list(raw_result)
    else:
        payloads = [raw_result]

    regions: list[OCRRegion] = []
    for item in payloads:
        payload = _result_mapping(item)
        nested_result = payload.get("res")
        if isinstance(nested_result, Mapping):
            payload = nested_result

        texts = _as_list(payload.get("rec_texts"))
        scores = _as_list(payload.get("rec_scores"))
        # dt_polys is ignored: PaddleOCR does not filter it by recognition score,
        # so its indices are not guaranteed to line up with rec_texts.
        polygons = _as_list(payload.get("rec_polys"))
        boxes = _as_list(payload.get("rec_boxes"))

        region_count = max(len(texts), len(scores), len(polygons), len(boxes))
        for index in range(region_count):
            text = _text_at(texts, index)
            polygon = _box_at(polygons, index)
            if polygon is None:
                polygon = _box_at(boxes, index)
            score = _score_at(scores, index)
            if not text and polygon is None:
                continue
            regions.append(
                OCRRegion(text=text, bounding_box=polygon, confidence=score)
            )

    recognized_text = " ".join(region.text for region in regions if region.text)
    confidence_values = [
        region.confidence
        for region in regions
        if region.text and region.confidence is not None
    ]
    mean_confidence = (
        float(np.mean(confidence_values)) if confidence_values else None
    )
    return OCRResult(
        image_name=image_name,
        ocr_engine="PaddleOCR",
        extracted_text=recognized_text,
        regions=tuple(regions),
        confidence=mean_confidence,
        processing_time=max(0.0, float(processing_time)),
        preprocessing_method=preprocessing_method,
    )


class PaddleOCREngine:
    """Run PaddleOCR 3.x on one image at a time, reusing one initialized model.

    Model construction is lazy: importing this module does not require PaddleOCR
    to be installed, and invalid inputs do not trigger downloads or model loading.
    """

    def __init__(
        self,
        config: OCRConfig | None = None,
        paddle_ocr_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self._paddle_ocr_factory = paddle_ocr_factory
        self._ocr: Any | None = None
        self._initialization_attempted = False
        self._initialization_error: str | None = None
        self.initialization_time: float | None = None

    def process(
        self,
        image: np.ndarray | str | Path | None,
        image_name: str | None = None,
        preprocessing_method: str | None = None,
    ) -> OCRResult:
        """Process a decoded original/preprocessed image or a supported image path."""

        started = time.perf_counter()
        resolved_name = self._image_name(image, image_name)
        try:
            prepared_image = self._prepare_input(image)
        except (ImageLoadError, ValueError, TypeError, cv2.error) as error:
            return self._error_result(
                resolved_name,
                started,
                f"Invalid image input: {error}",
                preprocessing_method,
            )

        initialization_started = time.perf_counter()
        try:
            ocr = self._get_ocr()
        except OCREngineError as error:
            return self._error_result(
                resolved_name,
                started,
                str(error),
                preprocessing_method,
            )
        # Shift the start so a first call does not report model loading as OCR time.
        started += time.perf_counter() - initialization_started

        try:
            raw_result = ocr.predict(prepared_image)
            return parse_paddle_result(
                raw_result,
                image_name=resolved_name,
                processing_time=time.perf_counter() - started,
                preprocessing_method=preprocessing_method,
            )
        except Exception as error:
            logger.exception("PaddleOCR inference or result parsing failed.")
            return self._error_result(
                resolved_name,
                started,
                f"PaddleOCR inference failed: {error}",
                preprocessing_method,
            )

    def _get_ocr(self) -> Any:
        if self._ocr is not None:
            return self._ocr
        if self._initialization_attempted:
            raise OCREngineError(
                self._initialization_error or "PaddleOCR initialization failed."
            )

        self._initialization_attempted = True
        started = time.perf_counter()
        try:
            factory = self._paddle_ocr_factory
            if factory is None:
                from paddleocr import PaddleOCR

                factory = PaddleOCR
            self._ocr = factory(
                **self._model_selection(),
                device=self.config.device,
                engine="paddle",
                enable_mkldnn=self.config.enable_mkldnn,
                text_det_limit_side_len=self.config.text_det_max_side_len,
                text_det_limit_type="max",
                use_doc_orientation_classify=self.config.use_doc_orientation_classify,
                use_doc_unwarping=self.config.use_doc_unwarping,
                use_textline_orientation=self.config.use_textline_orientation,
            )
            self.initialization_time = time.perf_counter() - started
            return self._ocr
        except Exception as error:
            message = (
                "Could not initialize PaddleOCR. Install the CPU dependencies with "
                "'python -m pip install -r requirements.txt'. "
                f"Initialization error: {error}"
            )
            self._initialization_error = message
            logger.exception("Could not initialize PaddleOCR.")
            raise OCREngineError(message) from error

    def _model_selection(self) -> dict[str, str]:
        """Choose models by name or language; PaddleOCR ignores lang if names are set."""

        config = self.config
        if config.text_detection_model_name and config.text_recognition_model_name:
            return {
                "text_detection_model_name": config.text_detection_model_name,
                "text_recognition_model_name": config.text_recognition_model_name,
            }
        if config.lang == "en":
            return dict(_LIGHTWEIGHT_ENGLISH_MODELS)
        return {"lang": config.lang}

    @staticmethod
    def _prepare_input(image: np.ndarray | str | Path | None) -> np.ndarray:
        if isinstance(image, (str, Path)):
            image = load_image(image)
        if not _is_supported_image(image):
            raise ValueError(
                "Image must be a non-empty uint8/uint16 array with 1, 3, or 4 channels."
            )

        if image.dtype == np.uint16:
            prepared = np.right_shift(image, 8).astype(np.uint8)
        else:
            prepared = image.copy()
        if prepared.ndim == 2:
            prepared = cv2.cvtColor(prepared, cv2.COLOR_GRAY2BGR)
        elif prepared.shape[2] == 1:
            prepared = cv2.cvtColor(prepared[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif prepared.shape[2] == 4:
            prepared = cv2.cvtColor(prepared, cv2.COLOR_BGRA2BGR)
        return prepared

    @staticmethod
    def _image_name(
        image: np.ndarray | str | Path | None, image_name: str | None
    ) -> str:
        if image_name:
            return str(image_name)
        if isinstance(image, (str, Path)):
            return Path(image).name
        return "<array>"

    @staticmethod
    def _error_result(
        image_name: str,
        started: float,
        error_info: str,
        preprocessing_method: str | None,
    ) -> OCRResult:
        return OCRResult(
            image_name=image_name,
            ocr_engine="PaddleOCR",
            extracted_text="",
            regions=(),
            confidence=None,
            processing_time=max(0.0, time.perf_counter() - started),
            error_info=error_info,
            preprocessing_method=preprocessing_method,
        )


def _is_supported_image(image: object) -> bool:
    return bool(
        isinstance(image, np.ndarray)
        and image.size > 0
        and image.dtype in (np.uint8, np.uint16)
        and image.ndim in (2, 3)
        and (image.ndim == 2 or image.shape[2] in (1, 3, 4))
    )


def _result_mapping(result: Any) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result

    json_result = getattr(result, "json", None)
    if callable(json_result):
        json_result = json_result()
    if isinstance(json_result, str):
        try:
            json_result = json.loads(json_result)
        except json.JSONDecodeError as error:
            raise OCREngineError(f"PaddleOCR returned invalid JSON: {error}") from error
    if isinstance(json_result, Mapping):
        return json_result

    result_data = getattr(result, "res", None)
    if isinstance(result_data, Mapping):
        return {"res": result_data}
    raise OCREngineError(
        f"Unsupported PaddleOCR result type: {type(result).__name__}."
    )


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return [value.item()]
        return list(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _text_at(values: list[Any], index: int) -> str:
    if index >= len(values) or values[index] is None:
        return ""
    return str(values[index]).strip()


def _score_at(values: list[Any], index: int) -> float | None:
    if index >= len(values) or values[index] is None:
        return None
    try:
        value = float(np.asarray(values[index]).item())
    except (TypeError, ValueError, OverflowError):
        return None
    return value if np.isfinite(value) else None


def _box_at(values: list[Any], index: int) -> BoundingBox | None:
    if index >= len(values) or values[index] is None:
        return None
    try:
        coordinates = np.asarray(values[index], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if not coordinates.size or not np.isfinite(coordinates).all():
        return None
    if coordinates.ndim == 1 and coordinates.size == 4:
        x_min, y_min, x_max, y_max = (float(value) for value in coordinates)
        points = (
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        )
    elif coordinates.ndim == 2 and coordinates.shape[1] == 2:
        points = tuple(
            (float(point[0]), float(point[1])) for point in coordinates
        )
    else:
        return None
    return points if len(points) >= 2 else None
