"""Road-sign OCR analysis package."""

from roadsign_ocr.batch import BatchError, BatchProcessor, BatchSummary
from roadsign_ocr.config import (
    AppConfig,
    BatchConfig,
    EvaluationConfig,
    OCRConfig,
    PreprocessingConfig,
    QualityThresholds,
    ReportConfig,
)
from roadsign_ocr.evaluation import (
    EvaluationError,
    EvaluationReport,
    GroundTruth,
    OCRPrediction,
    evaluate,
    load_ground_truth,
)
from roadsign_ocr.evaluation_report import format_markdown, write_report
from roadsign_ocr.image_loader import ImageLoadError, load_image
from roadsign_ocr.ocr_engine import (
    OCREngineError,
    OCRRegion,
    OCRResult,
    PaddleOCREngine,
    parse_paddle_result,
)
from roadsign_ocr.preprocessing import (
    PreprocessingError,
    PreprocessingMethod,
    Preprocessor,
)
from roadsign_ocr.quality_analyzer import ImageQuality, QualityAnalyzer, QualityReport
from roadsign_ocr.reporting import ReportError, generate_report

__all__ = [
    "AppConfig",
    "BatchConfig",
    "BatchError",
    "BatchProcessor",
    "BatchSummary",
    "EvaluationConfig",
    "EvaluationError",
    "EvaluationReport",
    "GroundTruth",
    "ImageLoadError",
    "ImageQuality",
    "OCRConfig",
    "OCREngineError",
    "OCRPrediction",
    "OCRRegion",
    "OCRResult",
    "PaddleOCREngine",
    "PreprocessingConfig",
    "PreprocessingError",
    "PreprocessingMethod",
    "Preprocessor",
    "parse_paddle_result",
    "QualityAnalyzer",
    "QualityReport",
    "QualityThresholds",
    "ReportConfig",
    "ReportError",
    "evaluate",
    "format_markdown",
    "generate_report",
    "load_ground_truth",
    "load_image",
    "write_report",
]
