"""Score stored OCR output against manually verified ground truth.

This module never runs OCR. It compares ``OCRPrediction`` records with a
ground-truth CSV, so the same inputs always produce the same report.
"""

import csv
import hashlib
import io
import math
import re
import statistics
import unicodedata
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from roadsign_ocr.config import EvaluationConfig

if TYPE_CHECKING:
    from roadsign_ocr.ocr_engine import OCRResult

BASELINE_METHOD = "original"
UNKNOWN_QUALITY = "UNKNOWN"
GROUND_TRUTH_COLUMNS = ("image_name", "ground_truth_text")
CONFIDENCE_BIN_EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

_APOSTROPHES = re.compile("['‘’]")


class EvaluationError(ValueError):
    """Raised when evaluation inputs cannot be interpreted safely."""


class SampleStatus(str, Enum):
    RECOGNIZED = "RECOGNIZED"
    UNREADABLE = "UNREADABLE"
    FAILED = "FAILED"


@dataclass(frozen=True)
class GroundTruthIssue:
    """A ground-truth row that was excluded or needs attention."""

    line: int | None
    image_name: str
    reason: str


@dataclass(frozen=True)
class GroundTruth:
    """Usable ground-truth texts, plus every problem found while reading them."""

    entries: Mapping[str, str]
    issues: tuple[GroundTruthIssue, ...] = ()
    sha256: str | None = None


@dataclass(frozen=True)
class OCRPrediction:
    """Stored OCR output for one image and one preprocessing method."""

    image_name: str
    text: str
    preprocessing_method: str = BASELINE_METHOD
    quality_label: str = UNKNOWN_QUALITY
    confidence: float | None = None
    error: str | None = None

    @classmethod
    def from_ocr_result(
        cls, result: "OCRResult", quality_label: str | None = None
    ) -> "OCRPrediction":
        """Convert engine output; an unlabelled method is taken to be the original."""

        return cls(
            image_name=result.image_name,
            text=result.extracted_text,
            preprocessing_method=_plain(
                result.preprocessing_method or BASELINE_METHOD
            ),
            quality_label=_plain(quality_label or UNKNOWN_QUALITY),
            confidence=result.confidence,
            error=result.error_info,
        )


@dataclass(frozen=True)
class SampleEvaluation:
    """Per-image scores, with original and normalized text."""

    image_name: str
    preprocessing_method: str
    quality_label: str
    status: SampleStatus
    ground_truth_text: str
    predicted_text: str
    normalized_ground_truth: str
    normalized_prediction: str
    character_errors: int
    reference_characters: int
    word_errors: int
    reference_words: int
    cer: float
    wer: float
    exact_match: bool
    confidence: float | None
    error: str | None


@dataclass(frozen=True)
class MetricSummary:
    """Aggregate scores; ``None`` means there was nothing to measure.

    ``cer`` and ``wer`` are corpus-level: total errors over total reference
    length. The ``mean_*`` values weight every image equally.
    """

    evaluated_images: int
    failed: int
    unreadable: int
    exact_matches: int
    cer: float | None
    wer: float | None
    mean_cer: float | None
    mean_wer: float | None
    exact_match_accuracy: float | None


@dataclass(frozen=True)
class GroupMetrics:
    preprocessing_method: str
    quality_label: str | None
    metrics: MetricSummary


@dataclass(frozen=True)
class PreprocessingComparison:
    """Original versus one method, restricted to images scored with both."""

    preprocessing_method: str
    paired_images: int
    original: MetricSummary
    processed: MetricSummary
    cer_change: float | None
    wer_change: float | None
    exact_match_change: float | None
    improved_images: int
    worsened_images: int
    unchanged_images: int


@dataclass(frozen=True)
class ConfidenceDistribution:
    """Engine-reported confidence, which is not a measure of accuracy."""

    preprocessing_method: str
    count: int
    missing: int
    minimum: float | None
    median: float | None
    mean: float | None
    maximum: float | None
    bin_edges: tuple[float, ...]
    bin_counts: tuple[int, ...]


@dataclass(frozen=True)
class EvaluationReport:
    config: EvaluationConfig
    ground_truth_sha256: str | None
    evaluated_images: int
    evaluated_predictions: int
    samples: tuple[SampleEvaluation, ...]
    by_method: tuple[GroupMetrics, ...]
    by_quality: tuple[GroupMetrics, ...]
    comparisons: tuple[PreprocessingComparison, ...]
    confidence: tuple[ConfidenceDistribution, ...]
    ground_truth_issues: tuple[GroundTruthIssue, ...]
    predictions_without_ground_truth: tuple[str, ...]
    ground_truth_without_predictions: tuple[str, ...]


def normalize_text(text: str, config: EvaluationConfig | None = None) -> str:
    """Apply the one normalization used for both ground truth and OCR output."""

    config = config or EvaluationConfig()
    normalized = unicodedata.normalize("NFKC", text)
    if config.ignore_case:
        normalized = unicodedata.normalize("NFKC", normalized.casefold())
    if config.ignore_punctuation:
        normalized = _APOSTROPHES.sub("", normalized)
        normalized = "".join(
            " " if unicodedata.category(character).startswith("P") else character
            for character in normalized
        )
    return " ".join(normalized.split())


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Levenshtein distance with unit-cost insertions, deletions, substitutions."""

    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, start=1):
        current = [row]
        for column, actual in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(
    reference: str, hypothesis: str, config: EvaluationConfig | None = None
) -> float | None:
    """Return CER, which can exceed 1.0, or ``None`` when it is undefined.

    Two empty texts score 0.0. Text predicted for an empty reference has no
    reference length to divide by, so its rate is undefined.
    """

    expected = normalize_text(reference, config)
    actual = normalize_text(hypothesis, config)
    return _error_rate(edit_distance(expected, actual), len(expected))


def word_error_rate(
    reference: str, hypothesis: str, config: EvaluationConfig | None = None
) -> float | None:
    """Return WER over whitespace-separated words; see ``character_error_rate``."""

    expected = normalize_text(reference, config).split()
    actual = normalize_text(hypothesis, config).split()
    return _error_rate(edit_distance(expected, actual), len(expected))


def is_exact_match(
    reference: str, hypothesis: str, config: EvaluationConfig | None = None
) -> bool:
    return normalize_text(reference, config) == normalize_text(hypothesis, config)


def load_ground_truth(path: str | Path) -> GroundTruth:
    """Read an ``image_name,ground_truth_text`` CSV encoded as UTF-8.

    An unusable file raises ``EvaluationError``. Individual bad rows are excluded
    and reported. Blank text means "not verified" and is never scored.
    """

    source = Path(path)
    try:
        content = source.read_bytes()
    except OSError as error:
        raise EvaluationError(
            f"Could not read ground-truth file {source}: {error}"
        ) from error
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise EvaluationError(
            f"Ground-truth file must be UTF-8 encoded: {source}"
        ) from error

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows: dict[str, list[tuple[int, str]]] = defaultdict(list)
    issues: list[GroundTruthIssue] = []
    try:
        header = next(reader, None)
        if header is None or tuple(
            column.strip() for column in header
        ) != GROUND_TRUTH_COLUMNS:
            raise EvaluationError(
                f"Ground-truth header must be '{','.join(GROUND_TRUTH_COLUMNS)}'."
            )
        for row in reader:
            line = reader.line_num
            if not row:
                continue
            name = row[0].strip()
            if len(row) != len(GROUND_TRUTH_COLUMNS):
                issues.append(
                    GroundTruthIssue(
                        line,
                        name,
                        f"Expected 2 columns but found {len(row)}; "
                        "quote text that contains commas.",
                    )
                )
            elif not name:
                issues.append(GroundTruthIssue(line, "", "Missing image_name."))
            else:
                rows[name].append((line, row[1]))
    except csv.Error as error:
        raise EvaluationError(
            f"Malformed ground-truth CSV near line {reader.line_num}: {error}"
        ) from error

    entries: dict[str, str] = {}
    for name, candidates in rows.items():
        if len({value for _, value in candidates}) > 1:
            issues.extend(
                GroundTruthIssue(
                    line, name, "Conflicting duplicate entries; image excluded."
                )
                for line, _ in candidates
            )
            continue
        issues.extend(
            GroundTruthIssue(line, name, "Repeated identical entry; counted once.")
            for line, _ in candidates[1:]
        )
        line, value = candidates[0]
        if value.strip():
            entries[name] = value
        else:
            issues.append(
                GroundTruthIssue(
                    line, name, "Missing ground_truth_text; image not verified."
                )
            )

    return GroundTruth(
        entries=entries,
        issues=tuple(sorted(issues, key=lambda issue: (issue.line, issue.reason))),
        sha256=hashlib.sha256(content).hexdigest(),
    )


def evaluate(
    predictions: Iterable[OCRPrediction],
    ground_truth: GroundTruth,
    config: EvaluationConfig | None = None,
) -> EvaluationReport:
    """Compare predictions with verified text; unverified images are never scored.

    Failed OCR and empty output are scored as if all text had been missed, so
    they lower the results instead of disappearing from them.
    """

    config = config or EvaluationConfig()
    ordered = sorted(
        predictions,
        key=lambda item: (item.image_name, _plain(item.preprocessing_method)),
    )
    seen: set[tuple[str, str]] = set()
    for prediction in ordered:
        key = (prediction.image_name, _plain(prediction.preprocessing_method))
        if key in seen:
            raise EvaluationError(
                f"Duplicate prediction for image {key[0]!r} with method {key[1]!r}."
            )
        seen.add(key)

    issues = list(ground_truth.issues)
    references: dict[str, str] = {}
    for name, text in ground_truth.entries.items():
        if normalize_text(text, config):
            references[name] = text
        else:
            issues.append(
                GroundTruthIssue(None, name, "No text remains after normalization.")
            )

    samples = tuple(
        _evaluate_sample(prediction, references[prediction.image_name], config)
        for prediction in ordered
        if prediction.image_name in references
    )
    by_method: dict[str, list[SampleEvaluation]] = defaultdict(list)
    by_quality: dict[tuple[str, str], list[SampleEvaluation]] = defaultdict(list)
    for sample in samples:
        by_method[sample.preprocessing_method].append(sample)
        by_quality[sample.preprocessing_method, sample.quality_label].append(sample)
    methods = sorted(by_method, key=_method_order)
    predicted_names = {prediction.image_name for prediction in ordered}

    return EvaluationReport(
        config=config,
        ground_truth_sha256=ground_truth.sha256,
        evaluated_images=len({sample.image_name for sample in samples}),
        evaluated_predictions=len(samples),
        samples=samples,
        by_method=tuple(
            GroupMetrics(method, None, _summarize(by_method[method]))
            for method in methods
        ),
        by_quality=tuple(
            GroupMetrics(method, quality, _summarize(by_quality[method, quality]))
            for method, quality in sorted(
                by_quality, key=lambda key: (_method_order(key[0]), key[1])
            )
        ),
        comparisons=tuple(
            _compare(method, by_method.get(BASELINE_METHOD, []), by_method[method])
            for method in methods
            if method != BASELINE_METHOD
        ),
        confidence=tuple(
            _confidence_distribution(method, by_method[method]) for method in methods
        ),
        ground_truth_issues=tuple(issues),
        predictions_without_ground_truth=tuple(
            sorted(predicted_names - references.keys())
        ),
        ground_truth_without_predictions=tuple(
            sorted(references.keys() - predicted_names)
        ),
    )


def _plain(value: str) -> str:
    """Return the value of a string enum such as ImageQuality, or a plain string."""

    return str(value.value) if isinstance(value, Enum) else str(value)


def _method_order(method: str) -> tuple[bool, str]:
    return (method != BASELINE_METHOD, method)


def _error_rate(errors: int, reference_length: int) -> float | None:
    if reference_length:
        return errors / reference_length
    return None if errors else 0.0


def _evaluate_sample(
    prediction: OCRPrediction, reference: str, config: EvaluationConfig
) -> SampleEvaluation:
    if prediction.error:
        status = SampleStatus.FAILED
    elif not prediction.text.strip():
        status = SampleStatus.UNREADABLE
    else:
        status = SampleStatus.RECOGNIZED

    scored_text = prediction.text if status is SampleStatus.RECOGNIZED else ""
    expected = normalize_text(reference, config)
    actual = normalize_text(scored_text, config)
    expected_words = expected.split()
    character_errors = edit_distance(expected, actual)
    word_errors = edit_distance(expected_words, actual.split())
    return SampleEvaluation(
        image_name=prediction.image_name,
        preprocessing_method=_plain(prediction.preprocessing_method),
        quality_label=_plain(prediction.quality_label),
        status=status,
        ground_truth_text=reference,
        predicted_text=prediction.text,
        normalized_ground_truth=expected,
        normalized_prediction=actual,
        character_errors=character_errors,
        reference_characters=len(expected),
        word_errors=word_errors,
        reference_words=len(expected_words),
        cer=character_errors / len(expected),
        wer=word_errors / len(expected_words),
        exact_match=expected == actual,
        confidence=_valid_confidence(prediction.confidence),
        error=prediction.error,
    )


def _valid_confidence(value: float | None) -> float | None:
    if value is None or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value)


def _summarize(samples: Sequence[SampleEvaluation]) -> MetricSummary:
    count = len(samples)
    exact = sum(sample.exact_match for sample in samples)
    return MetricSummary(
        evaluated_images=count,
        failed=sum(sample.status is SampleStatus.FAILED for sample in samples),
        unreadable=sum(sample.status is SampleStatus.UNREADABLE for sample in samples),
        exact_matches=exact,
        cer=_ratio(
            sum(sample.character_errors for sample in samples),
            sum(sample.reference_characters for sample in samples),
        ),
        wer=_ratio(
            sum(sample.word_errors for sample in samples),
            sum(sample.reference_words for sample in samples),
        ),
        mean_cer=statistics.fmean(s.cer for s in samples) if samples else None,
        mean_wer=statistics.fmean(s.wer for s in samples) if samples else None,
        exact_match_accuracy=_ratio(exact, count),
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _compare(
    method: str,
    baseline: Sequence[SampleEvaluation],
    processed: Sequence[SampleEvaluation],
) -> PreprocessingComparison:
    originals = {sample.image_name: sample for sample in baseline}
    pairs = [
        (originals[sample.image_name], sample)
        for sample in processed
        if sample.image_name in originals
    ]
    before = _summarize([original for original, _ in pairs])
    after = _summarize([sample for _, sample in pairs])
    changes = [
        sample.character_errors - original.character_errors
        for original, sample in pairs
    ]
    return PreprocessingComparison(
        preprocessing_method=method,
        paired_images=len(pairs),
        original=before,
        processed=after,
        cer_change=_difference(after.cer, before.cer),
        wer_change=_difference(after.wer, before.wer),
        exact_match_change=_difference(
            after.exact_match_accuracy, before.exact_match_accuracy
        ),
        improved_images=sum(change < 0 for change in changes),
        worsened_images=sum(change > 0 for change in changes),
        unchanged_images=sum(change == 0 for change in changes),
    )


def _difference(after: float | None, before: float | None) -> float | None:
    return None if after is None or before is None else after - before


def _confidence_distribution(
    method: str, samples: Sequence[SampleEvaluation]
) -> ConfidenceDistribution:
    values = [s.confidence for s in samples if s.confidence is not None]
    bins = [0] * (len(CONFIDENCE_BIN_EDGES) - 1)
    for value in values:
        # Bins include their lower edge; the last one also includes 1.0.
        bins[min(bisect_right(CONFIDENCE_BIN_EDGES, value) - 1, len(bins) - 1)] += 1
    return ConfidenceDistribution(
        preprocessing_method=method,
        count=len(values),
        missing=len(samples) - len(values),
        minimum=min(values, default=None),
        median=statistics.median(values) if values else None,
        mean=statistics.fmean(values) if values else None,
        maximum=max(values, default=None),
        bin_edges=CONFIDENCE_BIN_EDGES,
        bin_counts=tuple(bins),
    )
