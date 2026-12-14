"""Render an evaluation report as Markdown, JSON, and a per-image CSV."""

import csv
import io
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, fields
from pathlib import Path

from roadsign_ocr.evaluation import (
    EvaluationReport,
    MetricSummary,
    SampleEvaluation,
    SampleStatus,
)

_METRIC_HEADERS = (
    "Images",
    "CER",
    "WER",
    "Exact match",
    "Mean image CER",
    "Mean image WER",
    "Failed",
    "Unreadable",
)


def format_markdown(report: EvaluationReport) -> str:
    """Return a deterministic comparison report, without timestamps."""

    config = report.config
    lines = [
        "# OCR evaluation report",
        "",
        f"- Evaluated images: {report.evaluated_images}",
        "- Evaluated predictions (image and method pairs): "
        f"{report.evaluated_predictions}",
        "- Normalization: Unicode NFKC, whitespace collapsed, "
        f"ignore case: {_yes_no(config.ignore_case)}, "
        f"ignore punctuation: {_yes_no(config.ignore_punctuation)}",
        f"- Ground-truth SHA-256: {report.ground_truth_sha256 or 'n/a'}",
        "",
        "CER and WER are total errors divided by total reference length; lower is "
        "better and values can exceed 100%. Failed and unreadable samples are "
        "included and scored as if all text had been missed.",
        "",
    ]
    if not report.samples:
        lines += [
            "**No image has both a prediction and verified ground truth, so no "
            "accuracy metrics were calculated.**",
            "",
        ]

    lines += ["## Performance by preprocessing method", ""]
    lines += _table(
        ("Method", *_METRIC_HEADERS),
        (
            (group.preprocessing_method, *_metric_cells(group.metrics))
            for group in report.by_method
        ),
    )
    lines += [
        "## Original versus preprocessing",
        "",
        "Each row uses only images evaluated with both the original and the method. "
        "Changes are in percentage points (pp); a negative CER or WER change is an "
        "improvement. Improved and worsened counts are based on character errors.",
        "",
    ]
    lines += _table(
        (
            "Method",
            "Paired images",
            "Original CER",
            "Method CER",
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
                _percent(item.original.cer),
                _percent(item.processed.cer),
                _points(item.cer_change),
                _points(item.wer_change),
                _points(item.exact_match_change),
                item.improved_images,
                item.worsened_images,
                item.unchanged_images,
            )
            for item in report.comparisons
        ),
    )
    lines += ["## Performance by image quality", ""]
    lines += _table(
        ("Method", "Quality", *_METRIC_HEADERS),
        (
            (
                group.preprocessing_method,
                group.quality_label,
                *_metric_cells(group.metrics),
            )
            for group in report.by_quality
        ),
    )
    lines += [
        "## OCR confidence distribution",
        "",
        "Confidence is the OCR engine's own per-image score. It is not accuracy.",
        "",
    ]
    lines += _table(
        ("Method", "Images", "No confidence", "Min", "Median", "Mean", "Max"),
        (
            (
                item.preprocessing_method,
                item.count,
                item.missing,
                *(
                    _decimal(value)
                    for value in (item.minimum, item.median, item.mean, item.maximum)
                ),
            )
            for item in report.confidence
        ),
    )
    if report.confidence:
        edges = report.confidence[0].bin_edges
        lines += _table(
            (
                "Confidence range",
                *(item.preprocessing_method for item in report.confidence),
            ),
            (
                (
                    f"{edges[index]:.1f} to {edges[index + 1]:.1f}",
                    *(item.bin_counts[index] for item in report.confidence),
                )
                for index in range(len(edges) - 1)
            ),
        )

    lines += ["## Failed and unreadable samples", ""]
    lines += _table(
        ("Image", "Method", "Quality", "Status", "Ground truth", "Error"),
        (
            (
                sample.image_name,
                sample.preprocessing_method,
                sample.quality_label,
                sample.status.value,
                sample.ground_truth_text,
                sample.error or "No text returned",
            )
            for sample in report.samples
            if sample.status is not SampleStatus.RECOGNIZED
        ),
    )
    lines += ["## Per-image results", ""]
    lines += _table(
        (
            "Image",
            "Method",
            "Quality",
            "Ground truth",
            "OCR text",
            "CER",
            "WER",
            "Exact",
        ),
        (
            (
                sample.image_name,
                sample.preprocessing_method,
                sample.quality_label,
                sample.ground_truth_text,
                sample.predicted_text,
                _percent(sample.cer),
                _percent(sample.wer),
                _yes_no(sample.exact_match),
            )
            for sample in report.samples
        ),
    )
    lines += ["## Ground-truth problems", ""]
    lines += _table(
        ("CSV line", "Image", "Problem"),
        (
            (issue.line or "n/a", issue.image_name or "n/a", issue.reason)
            for issue in report.ground_truth_issues
        ),
    )
    lines += ["## Not evaluated", ""]
    lines += _table(
        ("Image", "Reason"),
        [
            (name, "No usable ground truth")
            for name in report.predictions_without_ground_truth
        ]
        + [
            (name, "No OCR prediction")
            for name in report.ground_truth_without_predictions
        ],
    )
    return "\n".join(lines).rstrip() + "\n"


def format_json(report: EvaluationReport) -> str:
    return (
        json.dumps(asdict(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def format_samples_csv(report: EvaluationReport) -> str:
    """Return per-image results, preserving original and normalized text."""

    names = [field.name for field in fields(SampleEvaluation)]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, names, lineterminator="\n")
    writer.writeheader()
    for sample in report.samples:
        writer.writerow({**asdict(sample), "status": sample.status.value})
    return output.getvalue()


def write_report(
    report: EvaluationReport,
    directory: str | Path,
    name: str = "evaluation",
    overwrite: bool = False,
) -> tuple[Path, Path, Path]:
    """Write ``.md``, ``.json``, and per-image ``.csv`` files; return their paths."""

    if not name or Path(name).name != name:
        raise ValueError("Report name must be a plain file name.")
    target = Path(directory)
    outputs = {
        target / f"{name}.md": format_markdown(report).encode("utf-8"),
        target / f"{name}.json": format_json(report).encode("utf-8"),
        # The byte-order mark lets Excel recognize UTF-8.
        target / f"{name}_samples.csv": format_samples_csv(report).encode("utf-8-sig"),
    }
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Report already exists: {', '.join(existing)}")
    target.mkdir(parents=True, exist_ok=True)
    for path, content in outputs.items():
        path.write_bytes(content)
    markdown, json_file, samples = outputs
    return markdown, json_file, samples


def _metric_cells(metrics: MetricSummary) -> tuple[object, ...]:
    return (
        metrics.evaluated_images,
        _percent(metrics.cer),
        _percent(metrics.wer),
        f"{_percent(metrics.exact_match_accuracy)} "
        f"({metrics.exact_matches}/{metrics.evaluated_images})",
        _percent(metrics.mean_cer),
        _percent(metrics.mean_wer),
        metrics.failed,
        metrics.unreadable,
    )


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    body = ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    if not body:
        return ["None.", ""]
    return [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "|" + " --- |" * len(headers),
        *body,
        "",
    ]


def _cell(value: object) -> str:
    text = " ".join(str(value).split())
    for character in "\\|`*<":
        text = text.replace(character, "\\" + character)
    return text


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _points(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.2f} pp"


def _decimal(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"
