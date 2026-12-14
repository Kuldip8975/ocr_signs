"""Build a report folder from a finished or partial batch run.

The batch run's ``results.jsonl`` is the only source of results: OCR is never run
again. Accuracy comes from ``evaluate`` and only when ground truth is supplied.
"""

import csv
import io
import json
import logging
import os
import re
import shutil
import statistics
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from roadsign_ocr.batch import (
    EVALUATION_NAME,
    JOURNAL_FILE,
    MANIFEST_FILE,
    SUMMARY_FILE,
    ImageStatus,
    RunStatus,
    _hash_file,
    _Journal,
    _retry_while_open,
    predictions_from_records,
)
from roadsign_ocr.config import AppConfig, PreprocessingConfig, ReportConfig
from roadsign_ocr.evaluation import (
    BASELINE_METHOD,
    ConfidenceDistribution,
    EvaluationReport,
    GroundTruth,
    GroupMetrics,
    MetricSummary,
    OCRPrediction,
    SampleStatus,
    _confidence_distribution,
    evaluate,
    load_ground_truth,
    normalize_text,
)
from roadsign_ocr.evaluation_report import (
    _METRIC_HEADERS,
    _decimal,
    _metric_cells,
    _percent,
    _points,
    _table,
    write_report,
)
from roadsign_ocr.image_loader import load_image
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.preprocessing import Preprocessor

logger = logging.getLogger(__name__)

REPORT_FILE = "report.md"
REPORT_JSON_FILE = "report.json"
SUMMARY_CSV_FILE = "summary.csv"
REVIEW_CSV_FILE = "review.csv"
CONFIDENCE_NOTE = "Confidence is the OCR engine's own score. It is not accuracy."
_MAX_TABLE_ROWS = 50
_RATE_PANELS = (
    ("Character error rate", "cer"),
    ("Word error rate", "wer"),
    ("Exact match", "exact_match_accuracy"),
)


class ReportError(RuntimeError):
    """Raised when a report cannot be created safely."""


@dataclass(frozen=True)
class TimingSummary:
    """OCR seconds per image, without model loading or failed images."""

    count: int
    total: float
    mean: float
    median: float
    percentile_95: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class MethodSummary:
    preprocessing_method: str
    results: int
    failed: int
    unreadable: int
    confidence: ConfidenceDistribution
    timing: TimingSummary | None


@dataclass(frozen=True)
class ProblemFile:
    image_name: str
    status: str
    preprocessing_method: str
    error: str


@dataclass(frozen=True)
class UnreadableResult:
    image_name: str
    preprocessing_method: str
    quality_label: str


@dataclass(frozen=True)
class ReviewItem:
    """An image a person should check, with every reason it was selected."""

    image_name: str
    quality_label: str
    reasons: tuple[str, ...]
    texts: Mapping[str, str]


@dataclass
class _Visuals:
    annotated: dict[str, list[str]] = field(default_factory=dict)
    comparisons: dict[str, str] = field(default_factory=dict)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    eligible: int = 0


@dataclass(frozen=True)
class BatchData:
    settings: Mapping[str, Any]
    run: Mapping[str, Any]
    methods: tuple[str, ...]
    status_counts: Mapping[str, int]
    quality_counts: Mapping[str, int]
    summaries: tuple[MethodSummary, ...]
    seconds: Mapping[str, Sequence[float]]
    problems: tuple[ProblemFile, ...]
    unreadable: tuple[UnreadableResult, ...]
    review: tuple[ReviewItem, ...]
    evaluation: EvaluationReport | None


def generate_report(report: ReportConfig, config: AppConfig | None = None) -> Path:
    """Write a complete report folder and return the path of its Markdown file."""

    config = config or AppConfig()
    batch_dir = Path(report.batch_dir).resolve()
    output = Path(report.output_dir).resolve()
    settings = _batch_settings(batch_dir)
    input_dir = Path(settings["input_dir"])
    if output == batch_dir:
        raise ReportError("The report folder must differ from the batch results folder.")
    if output.is_relative_to(input_dir):
        raise ReportError("The report folder must be outside the input image folder.")
    if output.exists() and not output.is_dir():
        raise ReportError(f"The report path is not a folder: {output}")
    if output.is_dir() and any(output.iterdir()) and not report.overwrite:
        raise ReportError(
            f"Report folder is not empty: {output}. "
            "Allow overwriting or choose another output folder."
        )
    ground_truth = (
        load_ground_truth(report.ground_truth_path)
        if report.ground_truth_path is not None
        else None
    )

    journal, data = read_batch(
        batch_dir, ground_truth, report.review_confidence_below, config
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # Build beside the destination so a failure cannot damage an earlier report.
    with tempfile.TemporaryDirectory(prefix=".report-", dir=output.parent) as temporary:
        staging = Path(temporary)
        charts = _write_charts(staging, data)
        visuals = _write_visuals(staging, journal, data, input_dir, report.max_images)
        if data.evaluation is not None:
            write_report(data.evaluation, staging, EVALUATION_NAME)
        has_old_evaluation = (batch_dir / f"{EVALUATION_NAME}.json").exists()
        _write(staging / SUMMARY_CSV_FILE, _summary_csv(data), "utf-8-sig")
        _write(staging / REVIEW_CSV_FILE, _review_csv(data, visuals), "utf-8-sig")
        _write(
            staging / REPORT_FILE,
            _markdown(data, charts, visuals, report, has_old_evaluation),
        )
        files = sorted(
            path.relative_to(staging).as_posix()
            for path in staging.rglob("*")
            if path.is_file()
        )
        _write(
            staging / REPORT_JSON_FILE,
            _report_json(data, report, visuals, [*files, REPORT_JSON_FILE]),
        )
        _publish(staging, output, [*files, REPORT_JSON_FILE])
    logger.info("Report written to %s", output)
    return output / REPORT_FILE


def read_batch(
    batch_dir: Path,
    ground_truth: GroundTruth | None,
    review_below: float,
    config: AppConfig,
) -> tuple[_Journal, BatchData]:
    """Read a batch run without changing it; accuracy needs ground truth."""

    settings = _batch_settings(batch_dir)
    journal = _Journal(batch_dir / JOURNAL_FILE, read_only=True)
    methods = tuple(settings["preprocessing_methods"])
    evaluation = (
        evaluate(
            predictions_from_records(journal.records(), methods),
            ground_truth,
            config.evaluation,
        )
        if ground_truth is not None
        else None
    )
    run = _read_json(batch_dir / SUMMARY_FILE) or {}
    data = _collect(journal, settings, run, methods, evaluation, review_below, config)
    return journal, data


def saved_preprocessor(settings: Mapping[str, Any]) -> Preprocessor:
    """Recreate the preprocessing that a batch run used."""

    saved = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in settings["preprocessing"].items()
    }
    return Preprocessor(PreprocessingConfig(**saved))


def _batch_settings(batch_dir: Path) -> dict[str, Any]:
    settings = _read_json(batch_dir / MANIFEST_FILE)
    if settings is None or not (batch_dir / JOURNAL_FILE).is_file():
        raise ReportError(f"No batch results found in {batch_dir}")
    return settings


def _collect(
    journal: _Journal,
    settings: Mapping[str, Any],
    run: Mapping[str, Any],
    methods: tuple[str, ...],
    evaluation: EvaluationReport | None,
    review_below: float,
    config: AppConfig,
) -> BatchData:
    """Read the records once, keeping only what the report needs."""

    mismatches: dict[str, list[str]] = defaultdict(list)
    for sample in evaluation.samples if evaluation else ():
        if sample.status is SampleStatus.RECOGNIZED and not sample.exact_match:
            mismatches[sample.image_name].append(sample.preprocessing_method)

    statuses: Counter[str] = Counter()
    qualities: Counter[str] = Counter()
    seconds: dict[str, list[float]] = {method: [] for method in methods}
    predictions: dict[str, list[OCRPrediction]] = {method: [] for method in methods}
    problems: list[ProblemFile] = []
    unreadable: list[UnreadableResult] = []
    review: list[ReviewItem] = []
    for record in journal.records():
        name, status = record["image_name"], record["status"]
        quality = (record["quality"] or {}).get("label", "n/a")
        statuses[status] += 1
        if record["quality"]:
            qualities[quality] += 1
        reasons: list[str] = []
        if record["error"]:
            problems.append(ProblemFile(name, status, "", record["error"]))
            if status == ImageStatus.FAILED.value:
                reasons.append("could not be processed")
        texts: dict[str, str] = {}
        for result in record["results"]:
            method = result["preprocessing_method"]
            # Confidence only; the text is not needed and would use memory.
            predictions[method].append(
                OCRPrediction(
                    name, "", method, confidence=result["confidence"], error=result["error"]
                )
            )
            if result["error"]:
                problems.append(ProblemFile(name, status, method, result["error"]))
                reasons.append(f"{method}: OCR failed")
                continue
            seconds[method].append(result["processing_time_seconds"])
            texts[method] = result["text"]
            if not result["text"].strip():
                unreadable.append(UnreadableResult(name, method, quality))
                reasons.append(f"{method}: no text found")
                continue
            scores = [
                region["confidence"]
                for region in result["regions"]
                if region["text"] and region["confidence"] is not None
            ]
            if scores and min(scores) < review_below:
                reasons.append(f"{method}: lowest confidence {min(scores):.2f}")
        if len({normalize_text(text, config.evaluation) for text in texts.values()}) > 1:
            reasons.append("methods read different text")
        reasons += [
            f"{method}: differs from ground truth"
            for method in methods
            if method in mismatches.get(name, ())
        ]
        if reasons:
            review.append(ReviewItem(name, quality, tuple(reasons), texts))

    unreadable_counts = Counter(item.preprocessing_method for item in unreadable)
    return BatchData(
        settings=settings,
        run=run,
        methods=methods,
        status_counts={item.value: statuses[item.value] for item in ImageStatus},
        quality_counts=dict(sorted(qualities.items(), key=lambda item: (-item[1], item[0]))),
        summaries=tuple(
            MethodSummary(
                preprocessing_method=method,
                results=len(predictions[method]),
                failed=sum(bool(item.error) for item in predictions[method]),
                unreadable=unreadable_counts[method],
                confidence=_confidence_distribution(method, predictions[method]),
                timing=_timing(seconds[method]),
            )
            for method in methods
        ),
        seconds=seconds,
        problems=tuple(problems),
        unreadable=tuple(unreadable),
        review=tuple(review),
        evaluation=evaluation,
    )


def _timing(values: Sequence[float]) -> TimingSummary | None:
    if not values:
        return None
    return TimingSummary(
        count=len(values),
        total=sum(values),
        mean=statistics.fmean(values),
        median=statistics.median(values),
        percentile_95=float(np.percentile(values, 95)),
        minimum=min(values),
        maximum=max(values),
    )


def _write_charts(folder: Path, data: BatchData) -> dict[str, str]:
    """Draw each chart that has data, returning report-relative paths by topic."""

    # Matplotlib is slow to import, and other commands do not need it.
    from roadsign_ocr import visualization as draw

    (folder / "charts").mkdir()
    charts: dict[str, str] = {}

    def add(key: str) -> Path:
        charts[key] = f"charts/{key}.png"
        return folder / charts[key]

    if data.quality_counts:
        draw.save_bar_panels(
            add("quality_distribution"),
            "Image quality labels",
            "Number of images per label. Labels describe the image, not the OCR result.",
            list(data.quality_counts),
            [draw.MetricPanel("Images", list(data.quality_counts.values()), str)],
        )
    distributions = [item.confidence for item in data.summaries if item.confidence.count]
    if distributions:
        draw.save_confidence_histograms(
            add("confidence_distribution"),
            "OCR confidence by preprocessing method",
            CONFIDENCE_NOTE,
            distributions,
        )
    timed = {method: values for method, values in data.seconds.items() if values}
    if timed:
        draw.save_time_distribution(
            add("processing_time"),
            "OCR time by preprocessing method",
            "Box: middle half of images. Dark line: median. Whiskers: fastest and slowest.",
            timed,
        )
    if data.evaluation is None or not data.evaluation.samples:
        return charts

    count = data.evaluation.evaluated_images
    scope = f"Based on {count} image{'' if count == 1 else 's'} with ground truth. "
    better = "Lower CER and WER are better; higher exact match is better."

    def accuracy(key: str, title: str, labels: list[str], groups: list[GroupMetrics]):
        metrics = [group.metrics for group in groups]
        limit = _rate_limit(metrics)
        draw.save_bar_panels(
            add(key),
            title,
            scope + better,
            labels,
            [
                draw.MetricPanel(label, [getattr(m, name) for m in metrics], _percent, limit)
                for label, name in _RATE_PANELS
            ],
        )

    groups = list(data.evaluation.by_method)
    accuracy(
        "accuracy_by_method",
        "OCR accuracy by preprocessing method",
        [f"{g.preprocessing_method} (n={g.metrics.evaluated_images})" for g in groups],
        groups,
    )
    for method in (group.preprocessing_method for group in groups):
        selected = [
            g for g in data.evaluation.by_quality if g.preprocessing_method == method
        ]
        accuracy(
            f"accuracy_by_quality_{method}",
            f"OCR accuracy by image quality: {method}",
            [f"{g.quality_label} (n={g.metrics.evaluated_images})" for g in selected],
            selected,
        )
    paired = [item for item in data.evaluation.comparisons if item.paired_images]
    if paired:
        limit = _rate_limit(
            [metrics for item in paired for metrics in (item.original, item.processed)]
        )
        draw.save_bar_panels(
            add("preprocessing_comparison"),
            "Original images versus preprocessing",
            "Each row uses only images read with both the original and that method. "
            + better,
            [f"{p.preprocessing_method} (n={p.paired_images})" for p in paired],
            [
                draw.MetricPanel(
                    label,
                    [getattr(item.original, name) for item in paired],
                    _percent,
                    limit,
                    [getattr(item.processed, name) for item in paired],
                )
                for label, name in _RATE_PANELS
            ],
            legend=("Original image", "After preprocessing"),
        )
    return charts


def _rate_limit(metrics: Sequence[MetricSummary]) -> float:
    """Shared scale of at least 100%, since CER and WER can be higher."""

    return max(1.0, *(value or 0 for item in metrics for value in (item.cer, item.wer)))


def _write_visuals(
    folder: Path, journal: _Journal, data: BatchData, input_dir: Path, limit: int
) -> _Visuals:
    """Annotate images one at a time, taking those that need review first."""

    visuals = _Visuals()
    names = [
        record["image_name"] for record in journal.records() if record["results"]
    ]
    visuals.eligible = len(names)
    needs_review = {item.image_name for item in data.review}
    selected = set(sorted(names, key=lambda name: (name not in needs_review, name))[:limit])
    if not selected:
        return visuals
    (folder / "annotated").mkdir()
    (folder / "comparisons").mkdir()
    preprocessor = saved_preprocessor(data.settings)
    numbers = {name: number for number, name in enumerate(names, start=1)}
    done = 0
    for record in journal.records():
        name = record["image_name"]
        if name not in selected:
            continue
        safe_name = re.sub(r"[^\w-]+", "_", name)[:60]
        stem = f"{numbers[name]:05d}_{safe_name}"
        try:
            _visualize_record(folder, stem, record, input_dir, preprocessor, visuals)
        except (ValueError, OSError) as error:
            logger.warning("Could not visualize %s: %s", name, error)
            visuals.skipped.append((name, str(error)))
        done += 1
        if done % 25 == 0 or done == len(selected):
            logger.info("Annotated %d of %d images", done, len(selected))
    return visuals


def _visualize_record(
    folder: Path,
    stem: str,
    record: Mapping[str, Any],
    input_dir: Path,
    preprocessor: Preprocessor,
    visuals: _Visuals,
) -> None:
    from roadsign_ocr import visualization as draw

    name = record["image_name"]
    source = input_dir / name
    if not source.is_file():
        raise ValueError("The original image is no longer in the input folder.")
    if _hash_file(source) != record["sha256"]:
        raise ValueError("The original image has changed since OCR was run.")
    image = load_image(source)
    # Show exactly the 8-bit color image that the OCR engine receives.
    to_display = PaddleOCREngine._prepare_input

    panels: list[draw.ImagePanel] = []
    methods = [result["preprocessing_method"] for result in record["results"]]
    if BASELINE_METHOD not in methods:
        panels.append(
            draw.make_image_panel(BASELINE_METHOD, to_display(image), (), "OCR not run")
        )
    for result in record["results"]:
        method = result["preprocessing_method"]
        if result["error"]:
            panels.append(draw.ImagePanel(method, None, (), f"Failed: {result['error']}"))
            continue
        variant = image if method == BASELINE_METHOD else preprocessor.apply(image, method)
        if variant.shape[:2] != (result["processed_height"], result["processed_width"]):
            raise ValueError(f"The {method} image no longer matches the saved boxes.")
        panel = draw.make_image_panel(
            method,
            to_display(variant),
            result["regions"],
            f"Read: {result['text']}" if result["text"] else "No text found",
        )
        del variant
        panels.append(panel)
        path = f"annotated/{stem}__{method}.png"
        draw.save_annotated_image(
            folder / path, name, record["quality"]["label"], panel
        )
        visuals.annotated.setdefault(name, []).append(path)
    if any(panel.method != BASELINE_METHOD for panel in panels):
        panels.sort(key=lambda panel: panel.method != BASELINE_METHOD)
        path = f"comparisons/{stem}.png"
        draw.save_comparison(folder / path, name, panels)
        visuals.comparisons[name] = path


def _markdown(
    data: BatchData,
    charts: Mapping[str, str],
    visuals: _Visuals,
    report: ReportConfig,
    has_old_evaluation: bool,
) -> str:
    run_status = data.run.get("run_status", "UNKNOWN")
    total = sum(data.status_counts.values())
    lines = ["# Road-sign OCR report", ""]
    if run_status != RunStatus.COMPLETED.value:
        lines += [
            f"**This batch run is not complete (status: {run_status}). The report "
            "covers only the files finished so far.**",
            "",
        ]
    if not total:
        lines += ["**The batch run contains no files, so there is nothing to chart.**", ""]

    lines += ["## Batch summary", ""]
    lines += _table(
        ("Item", "Value"),
        (
            ("Run status", run_status),
            ("Input folder", data.settings["input_dir"]),
            ("Preprocessing methods", ", ".join(data.methods)),
            ("Files recorded", total),
            *(
                (label, data.status_counts[status.value])
                for label, status in (
                    ("Completed", ImageStatus.COMPLETED),
                    ("Failed", ImageStatus.FAILED),
                    ("Duplicates, not read again", ImageStatus.DUPLICATE),
                    ("Unsupported files", ImageStatus.UNSUPPORTED),
                )
            ),
            ("Files still pending", data.run.get("pending_files", "n/a")),
            ("Images needing manual review", len(data.review)),
            ("PaddleOCR version", data.settings.get("paddleocr_version") or "n/a"),
            ("PaddlePaddle version", data.settings.get("paddlepaddle_version") or "n/a"),
        ),
    )
    lines += _table(
        ("Method", "Results", "Failed", "No text found"),
        (
            (item.preprocessing_method, item.results, item.failed, item.unreadable)
            for item in data.summaries
        ),
    )

    lines += ["## OCR accuracy", ""]
    lines += _accuracy_lines(data, charts, has_old_evaluation)

    lines += ["## Image quality", ""]
    lines += _chart(charts, "quality_distribution", "Number of images per quality label")
    lines += _table(("Quality label", "Images"), data.quality_counts.items())

    lines += ["## OCR confidence", "", CONFIDENCE_NOTE, ""]
    lines += _chart(charts, "confidence_distribution", "Confidence histogram per method")
    lines += _table(
        ("Method", "Images", "No confidence", "Min", "Median", "Mean", "Max"),
        (
            (
                item.preprocessing_method,
                item.confidence.count,
                item.confidence.missing,
                *(
                    _decimal(value)
                    for value in (
                        item.confidence.minimum,
                        item.confidence.median,
                        item.confidence.mean,
                        item.confidence.maximum,
                    )
                ),
            )
            for item in data.summaries
        ),
    )

    lines += [
        "## Processing time",
        "",
        "OCR seconds per image, without model loading or failed images.",
        "",
    ]
    lines += _chart(charts, "processing_time", "OCR time per method")
    lines += _table(
        ("Method", "Images", "Total", "Mean", "Median", "95th percentile", "Min", "Max"),
        (
            (
                item.preprocessing_method,
                item.timing.count,
                *(
                    f"{value:.2f}"
                    for value in (
                        item.timing.total,
                        item.timing.mean,
                        item.timing.median,
                        item.timing.percentile_95,
                        item.timing.minimum,
                        item.timing.maximum,
                    )
                ),
            )
            for item in data.summaries
            if item.timing
        ),
    )
    elapsed = data.run.get("elapsed_seconds")
    if elapsed is not None:
        loading = data.run.get("model_initialization_seconds")
        lines += [
            f"The most recent batch session took {elapsed:.1f} seconds in total"
            + (f", including {loading:.1f} to load the models." if loading else "."),
            "",
        ]

    lines += ["## Failed and unsupported files", ""]
    lines += _limited_table(
        ("File", "Status", "Method", "Error"),
        [
            (p.image_name, p.status, p.preprocessing_method or "all", p.error)
            for p in data.problems
        ],
        "errors.csv in the batch folder",
    )
    lines += ["## Unreadable images", "", "OCR ran without an error but found no text.", ""]
    lines += _limited_table(
        ("Image", "Method", "Quality"),
        [
            (item.image_name, item.preprocessing_method, item.quality_label)
            for item in data.unreadable
        ],
        REVIEW_CSV_FILE,
    )
    lines += [
        "## Manual review",
        "",
        "Images are listed when OCR failed or found no text, any text region has "
        f"confidence below {report.review_confidence_below:.2f}, methods read "
        "different text, or the text differs from ground truth. An image that is not "
        "listed can still be wrong.",
        "",
    ]
    lines += _limited_table(
        ("Image", "Quality", "Reasons", "OCR text"),
        [
            (item.image_name, item.quality_label, "; ".join(item.reasons), _texts(item))
            for item in data.review
        ],
        REVIEW_CSV_FILE,
    )

    lines += ["## Annotated images", ""]
    lines += [
        f"{len(visuals.annotated)} of {visuals.eligible} images with OCR results are "
        f"shown (limit {report.max_images}), starting with those that need review.",
        "",
    ]
    lines += _table(
        ("Image", "Text boxes", "Original versus processed"),
        (
            (
                name,
                ", ".join(
                    _link(path.rsplit("__", 1)[1].removesuffix(".png"), path)
                    for path in visuals.annotated.get(name, ())
                )
                or "n/a",
                _link("compare", visuals.comparisons[name])
                if name in visuals.comparisons
                else "n/a",
            )
            for name in sorted(visuals.annotated.keys() | visuals.comparisons.keys())
        ),
    )
    if visuals.skipped:
        lines += ["Images that could not be shown:", ""]
        lines += _limited_table(("Image", "Reason"), visuals.skipped, REPORT_JSON_FILE)
    return "\n".join(lines).rstrip() + "\n"


def _accuracy_lines(
    data: BatchData, charts: Mapping[str, str], has_old_evaluation: bool
) -> list[str]:
    evaluation = data.evaluation
    if evaluation is None:
        lines = [
            "**Not calculated: no verified ground truth was supplied for this report.**",
            "",
        ]
        if has_old_evaluation:
            lines += [
                "The batch folder contains an earlier evaluation. Supply the ground "
                "truth file again to include accuracy here.",
                "",
            ]
        return lines
    details = (
        f"Full details are in [{EVALUATION_NAME}.md]({EVALUATION_NAME}.md), including "
        "ground-truth problems and images that were not evaluated."
    )
    if not evaluation.samples:
        return [
            "**Not calculated: no processed image has usable ground truth.**",
            "",
            details,
            "",
        ]
    lines = [
        f"Based on {evaluation.evaluated_images} images with ground truth, out of "
        f"{data.status_counts[ImageStatus.COMPLETED.value]} completed and "
        f"{data.status_counts[ImageStatus.FAILED.value]} failed. Failed and unreadable "
        "images count as if all text had been missed.",
        "",
        details,
        "",
    ]
    lines += _chart(charts, "accuracy_by_method", "CER, WER and exact match per method")
    lines += _table(
        ("Method", *_METRIC_HEADERS),
        (
            (group.preprocessing_method, *_metric_cells(group.metrics))
            for group in evaluation.by_method
        ),
    )
    lines += ["### Accuracy by image quality", ""]
    for group in evaluation.by_method:
        lines += _chart(
            charts,
            f"accuracy_by_quality_{group.preprocessing_method}",
            f"Accuracy per quality label for {group.preprocessing_method}",
        )
    lines += _table(
        ("Method", "Quality", *_METRIC_HEADERS),
        (
            (group.preprocessing_method, group.quality_label, *_metric_cells(group.metrics))
            for group in evaluation.by_quality
        ),
    )
    lines += [
        "### Original versus preprocessing",
        "",
        "A negative CER or WER change is an improvement (pp: percentage points).",
        "",
    ]
    lines += _chart(
        charts, "preprocessing_comparison", "Original compared with each method"
    )
    lines += _table(
        (
            "Method",
            "Paired images",
            "CER change",
            "WER change",
            "Exact match change",
            "Improved",
            "Worsened",
            "Unchanged",
        ),
        (
            (
                item.preprocessing_method,
                item.paired_images,
                _points(item.cer_change),
                _points(item.wer_change),
                _points(item.exact_match_change),
                item.improved_images,
                item.worsened_images,
                item.unchanged_images,
            )
            for item in evaluation.comparisons
        ),
    )
    return lines


def _report_json(
    data: BatchData, report: ReportConfig, visuals: _Visuals, files: list[str]
) -> str:
    evaluation = data.evaluation
    accuracy: dict[str, Any] = {"status": "NOT_CALCULATED"}
    if evaluation is None:
        accuracy["reason"] = "No verified ground truth was supplied."
    elif not evaluation.samples:
        accuracy["reason"] = "No processed image has usable ground truth."
    else:
        accuracy = {
            "status": "CALCULATED",
            "evaluated_images": evaluation.evaluated_images,
            "by_method": [asdict(item) for item in evaluation.by_method],
            "by_quality": [asdict(item) for item in evaluation.by_quality],
            "comparisons": [asdict(item) for item in evaluation.comparisons],
        }
    # Lets a reader tell whether ground truth has changed since this report.
    accuracy["ground_truth_sha256"] = evaluation.ground_truth_sha256 if evaluation else None
    content = {
        "run_status": data.run.get("run_status", "UNKNOWN"),
        "pending_files": data.run.get("pending_files"),
        "batch_settings": data.settings,
        "status_counts": data.status_counts,
        "quality_counts": data.quality_counts,
        "methods": [asdict(item) for item in data.summaries],
        "confidence_note": CONFIDENCE_NOTE,
        "accuracy": accuracy,
        "problem_files": [asdict(item) for item in data.problems],
        "unreadable": [asdict(item) for item in data.unreadable],
        "review_confidence_below": report.review_confidence_below,
        "manual_review": [asdict(item) for item in data.review],
        "visualizations": {
            "eligible_images": visuals.eligible,
            "annotated": visuals.annotated,
            "comparisons": visuals.comparisons,
            "skipped": [
                {"image_name": name, "reason": reason} for name, reason in visuals.skipped
            ],
        },
        "files": files,
    }
    return json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def _summary_csv(data: BatchData) -> str:
    """One row per method; accuracy cells stay empty when it was not calculated."""

    metrics = {
        group.preprocessing_method: group.metrics
        for group in (data.evaluation.by_method if data.evaluation else ())
    }
    rows = []
    for item in data.summaries:
        timing, scores = item.timing, metrics.get(item.preprocessing_method)
        rows.append(
            {
                "preprocessing_method": item.preprocessing_method,
                "results": item.results,
                "failed": item.failed,
                "no_text_found": item.unreadable,
                "median_confidence": item.confidence.median,
                "mean_confidence": item.confidence.mean,
                "total_ocr_seconds": timing.total if timing else None,
                "mean_ocr_seconds": timing.mean if timing else None,
                "median_ocr_seconds": timing.median if timing else None,
                "percentile_95_ocr_seconds": timing.percentile_95 if timing else None,
                "images_with_ground_truth": scores.evaluated_images if scores else 0,
                "cer": scores.cer if scores else None,
                "wer": scores.wer if scores else None,
                "exact_match_accuracy": scores.exact_match_accuracy if scores else None,
            }
        )
    return _csv(tuple(rows[0]), (row.values() for row in rows))


def _review_csv(data: BatchData, visuals: _Visuals) -> str:
    return _csv(
        ("image_name", "quality_label", "reasons", "ocr_text", "annotated_images"),
        (
            (
                item.image_name,
                item.quality_label,
                "; ".join(item.reasons),
                _texts(item),
                "; ".join(visuals.annotated.get(item.image_name, ())),
            )
            for item in data.review
        ),
    )


def _csv(header: Sequence[str], rows: Iterable[Iterable[Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def _texts(item: ReviewItem) -> str:
    return "; ".join(f"{method}: {text or '(none)'}" for method, text in item.texts.items())


def _chart(charts: Mapping[str, str], key: str, description: str) -> list[str]:
    return [f"![{description}]({charts[key]})", ""] if key in charts else []


def _link(label: str, path: str) -> str:
    return f"[{label}]({quote(path)})"


def _limited_table(
    headers: Sequence[str], rows: Sequence[Sequence[object]], full_list: str
) -> list[str]:
    lines = _table(headers, rows[:_MAX_TABLE_ROWS])
    if len(rows) > _MAX_TABLE_ROWS:
        lines += [
            f"Showing {_MAX_TABLE_ROWS} of {len(rows)}. The full list is in {full_list}.",
            "",
        ]
    return lines


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise ReportError(f"Could not read {path}: {error}") from error
    if not isinstance(content, dict):
        raise ReportError(f"Unexpected content in {path}")
    return content


def _write(path: Path, content: str, encoding: str = "utf-8") -> None:
    path.write_bytes(content.encode(encoding, errors="backslashreplace"))


def _publish(staging: Path, output: Path, files: Sequence[str]) -> None:
    """Move a finished report into place, removing only files an old report made."""

    output.mkdir(parents=True, exist_ok=True)
    try:
        previous = (_read_json(output / REPORT_JSON_FILE) or {}).get("files", [])
    except ReportError:
        previous = []
    for name in previous:
        target = (output / str(name)).resolve()
        if target.is_relative_to(output) and target.is_file():
            _retry_while_open(target.unlink)
    for name in files:
        target = output / name
        target.parent.mkdir(exist_ok=True)
        _retry_while_open(partial(os.replace, staging / name, target))
    for folder in ("charts", "annotated", "comparisons"):
        if (output / folder).is_dir() and not any((output / folder).iterdir()):
            shutil.rmtree(output / folder)
