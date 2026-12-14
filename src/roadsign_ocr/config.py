"""Project paths and configurable image-quality thresholds."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)


@dataclass(frozen=True)
class QualityThresholds:
    """Thresholds used to classify image quality; metric units are documented below."""

    min_width: int = 64
    min_height: int = 64
    dark_brightness: float = 50.0
    good_brightness: float = 70.0
    blurry_laplacian_variance: float = 50.0
    good_laplacian_variance: float = 100.0
    low_contrast_stddev: float = 20.0
    good_contrast_stddev: float = 35.0

    def __post_init__(self) -> None:
        if self.min_width < 1 or self.min_height < 1:
            raise ValueError("Minimum image dimensions must be positive.")
        if not (
            0 <= self.dark_brightness <= self.good_brightness <= 255
            and self.blurry_laplacian_variance
            <= self.good_laplacian_variance
            and 0 <= self.low_contrast_stddev <= self.good_contrast_stddev <= 127.5
        ):
            raise ValueError("Quality thresholds must be ordered and within valid ranges.")


@dataclass(frozen=True)
class PreprocessingConfig:
    """CPU-friendly parameters for independently selected image transforms."""

    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    denoise_strength: int = 10
    denoise_color_strength: int = 10
    denoise_template_window_size: int = 7
    denoise_search_window_size: int = 21
    sharpen_amount: float = 1.0
    sharpen_kernel_size: int = 3
    adaptive_threshold_max_value: int = 255
    adaptive_threshold_block_size: int = 31
    adaptive_threshold_c: float = 7.0
    deskew_min_angle: float = 1.0
    deskew_max_angle: float = 15.0
    deskew_hough_threshold: int = 40
    deskew_min_line_length: int = 30
    deskew_max_line_gap: int = 10
    upscale_trigger_min_dimension: int = 256
    upscale_scale: float = 2.0
    upscale_max_dimension: int = 2048
    upscale_interpolation: str = "cubic"

    def __post_init__(self) -> None:
        if self.clahe_clip_limit <= 0:
            raise ValueError("CLAHE clip limit must be positive.")
        if (
            len(self.clahe_tile_grid_size) != 2
            or any(size < 1 for size in self.clahe_tile_grid_size)
        ):
            raise ValueError("CLAHE tile-grid dimensions must be positive.")
        if self.denoise_strength < 0 or self.denoise_color_strength < 0:
            raise ValueError("Denoising strengths cannot be negative.")
        if (
            self.denoise_template_window_size < 1
            or self.denoise_template_window_size % 2 == 0
            or self.denoise_search_window_size < 1
            or self.denoise_search_window_size % 2 == 0
        ):
            raise ValueError("Denoising window sizes must be positive odd numbers.")
        if self.sharpen_amount < 0:
            raise ValueError("Sharpening amount cannot be negative.")
        if self.sharpen_kernel_size < 1 or self.sharpen_kernel_size % 2 == 0:
            raise ValueError("Sharpening kernel size must be a positive odd number.")
        if (
            not 1 <= self.adaptive_threshold_max_value <= 255
            or self.adaptive_threshold_block_size < 3
            or self.adaptive_threshold_block_size % 2 == 0
        ):
            raise ValueError(
                "Adaptive threshold max value must be 1-255 and block size an odd number >= 3."
            )
        if (
            self.deskew_min_angle < 0
            or self.deskew_max_angle <= self.deskew_min_angle
            or self.deskew_max_angle > 45
            or self.deskew_hough_threshold < 1
            or self.deskew_min_line_length < 1
            or self.deskew_max_line_gap < 0
        ):
            raise ValueError("Deskew detection parameters are invalid.")
        if (
            self.upscale_trigger_min_dimension < 1
            or self.upscale_scale <= 1
            or self.upscale_max_dimension < 1
        ):
            raise ValueError("Upscaling dimensions and scale must be positive and valid.")
        if self.upscale_interpolation not in {"linear", "cubic", "lanczos"}:
            raise ValueError(
                "Upscaling interpolation must be 'linear', 'cubic', or 'lanczos'."
            )


@dataclass(frozen=True)
class OCRConfig:
    """CPU-first PaddleOCR 3.x runtime settings.

    Model names must be set together and take precedence over ``lang``. When they
    are unset, English uses the lightweight PP-OCRv6 "small" pair; any other
    language uses PaddleOCR's own default models for that language.
    """

    lang: str = "en"
    device: str = "cpu"
    text_detection_model_name: str | None = None
    text_recognition_model_name: str | None = None
    # PaddlePaddle 3.3.1's oneDNN CPU path raises NotImplementedError for these
    # models on Windows, and PaddleOCR enables it by default.
    enable_mkldnn: bool = False
    # Longest image side seen by the detector; bounds CPU time and memory.
    # Recognition still crops text from the full-resolution image.
    text_det_max_side_len: int = 960
    use_doc_orientation_classify: bool = False
    use_doc_unwarping: bool = False
    use_textline_orientation: bool = False

    def __post_init__(self) -> None:
        if not self.lang.strip():
            raise ValueError("OCR language cannot be empty.")
        if not self.device.strip():
            raise ValueError("OCR device cannot be empty.")
        if bool(self.text_detection_model_name) != bool(
            self.text_recognition_model_name
        ):
            raise ValueError(
                "Text detection and recognition model names must be set together."
            )
        if self.text_det_max_side_len < 32:
            raise ValueError("Text detection maximum side length must be at least 32.")


@dataclass(frozen=True)
class EvaluationConfig:
    """Text normalization applied equally to ground truth and OCR output."""

    ignore_case: bool = True
    ignore_punctuation: bool = False


@dataclass(frozen=True)
class BatchConfig:
    """What one folder-level OCR run reads, writes, and may replace."""

    input_dir: Path
    output_dir: Path
    preprocessing_methods: tuple[str, ...] = ("original",)
    recursive: bool = False
    resume: bool = False
    overwrite: bool = False
    process_duplicates: bool = False
    ground_truth_path: Path | None = None

    def __post_init__(self) -> None:
        if isinstance(self.preprocessing_methods, str) or not self.preprocessing_methods:
            raise ValueError("Preprocessing methods must be a non-empty sequence.")
        if len(set(self.preprocessing_methods)) != len(self.preprocessing_methods):
            raise ValueError("Preprocessing methods must not repeat.")
        if self.resume and self.overwrite:
            raise ValueError("Choose either resume or overwrite, not both.")


@dataclass(frozen=True)
class ReportConfig:
    """What one report reads and writes, and which images it highlights."""

    batch_dir: Path
    output_dir: Path
    ground_truth_path: Path | None = None
    overwrite: bool = False
    max_images: int = 100
    # A triage cutoff for manual review, not an accuracy estimate.
    review_confidence_below: float = 0.8

    def __post_init__(self) -> None:
        if self.max_images < 0:
            raise ValueError("Maximum number of annotated images cannot be negative.")
        if not 0 <= self.review_confidence_below <= 1:
            raise ValueError("Review confidence must be between 0 and 1.")


@dataclass(frozen=True)
class AppConfig:
    """Paths and lightweight runtime defaults shared across project phases."""

    project_root: Path = PROJECT_ROOT
    batch_size: int = 4
    quality_thresholds: QualityThresholds = field(default_factory=QualityThresholds)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("Batch size must be at least one.")

    @property
    def input_dir(self) -> Path:
        return self.project_root / "data" / "input"

    @property
    def ground_truth_dir(self) -> Path:
        return self.project_root / "data" / "ground_truth"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def rejected_dir(self) -> Path:
        return self.project_root / "data" / "rejected"

    @property
    def output_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def visualizations_dir(self) -> Path:
        return self.output_dir / "visualizations"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"
