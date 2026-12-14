"""Resumable folder-level OCR that holds one image in memory at a time.

``results.jsonl`` is the source of truth: one line is appended and flushed to disk
as each image finishes. The CSV, JSON, and summary files are rebuilt from it, so
they can always be regenerated after an interruption.
"""

import csv
import hashlib
import json
import logging
import multiprocessing
import os
import signal
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

from roadsign_ocr.config import SUPPORTED_IMAGE_EXTENSIONS, AppConfig, BatchConfig
from roadsign_ocr.evaluation import (
    GroundTruth,
    OCRPrediction,
    evaluate,
    load_ground_truth,
)
from roadsign_ocr.evaluation_report import write_report
from roadsign_ocr.image_loader import load_image
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.preprocessing import (
    PreprocessingError,
    PreprocessingMethod,
    Preprocessor,
)
from roadsign_ocr.quality_analyzer import QualityAnalyzer

logger = logging.getLogger(__name__)

MANIFEST_FILE = "run.json"
JOURNAL_FILE = "results.jsonl"
CSV_FILE = "results.csv"
JSON_FILE = "results.json"
ERRORS_FILE = "errors.csv"
SUMMARY_FILE = "summary.json"
LOG_FILE = "batch.log"
LOCK_FILE = "batch.lock"
EVALUATION_NAME = "evaluation"
_RUN_FILES = (
    MANIFEST_FILE,
    JOURNAL_FILE,
    CSV_FILE,
    JSON_FILE,
    ERRORS_FILE,
    SUMMARY_FILE,
    LOG_FILE,
    f"{EVALUATION_NAME}.md",
    f"{EVALUATION_NAME}.json",
    f"{EVALUATION_NAME}_samples.csv",
)
_CSV_COLUMNS = (
    "image_name",
    "status",
    "preprocessing_method",
    "text",
    "confidence",
    "region_count",
    "processing_time_seconds",
    "quality_label",
    "width",
    "height",
    "brightness",
    "contrast",
    "blur_score",
    "sha256",
    "duplicate_of",
    "error",
)
_HASH_CHUNK_BYTES = 1024 * 1024


class BatchError(RuntimeError):
    """Raised when a batch run cannot start or continue safely."""


class ImageStatus(str, Enum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    DUPLICATE = "DUPLICATE"
    UNSUPPORTED = "UNSUPPORTED"


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    INTERRUPTED = "INTERRUPTED"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class BatchSummary:
    """Processing statistics. These describe throughput, never OCR accuracy.

    ``average_seconds_per_completed_image`` covers loading, analysis,
    preprocessing, and OCR in this run, without one-time model initialization.
    """

    run_status: RunStatus
    input_dir: str
    output_dir: str
    preprocessing_methods: tuple[str, ...]
    batch_size: int
    discovered_files: int
    pending_files: int
    reused_files: int
    processed_this_run: int
    no_longer_in_input: int
    status_counts: dict[str, int]
    quality_counts: dict[str, int]
    method_statistics: dict[str, dict[str, Any]]
    elapsed_seconds: float
    model_initialization_seconds: float | None
    average_seconds_per_completed_image: float | None
    evaluation: str


@dataclass(frozen=True)
class _Entry:
    """The small part of a journal record kept in memory for every image."""

    offset: int
    status: str
    sha256: str | None
    duplicate_of: str | None
    quality_label: str | None
    # (method, seconds, returned text, failed)
    results: tuple[tuple[str, float, bool, bool], ...]


class BatchProcessor:
    """Run quality analysis, preprocessing, and OCR over the images in a folder."""

    def __init__(
        self,
        batch: BatchConfig,
        config: AppConfig | None = None,
        engine: PaddleOCREngine | None = None,
        should_stop: Callable[[], bool] | None = None,
        order: Callable[[list[str]], list[str]] | None = None,
        first: Callable[[], str | None] | None = None,
        workers: int = 1,
    ) -> None:
        """``should_stop`` is checked between images and acts like Ctrl+C.

        ``order`` arranges the file names, which are otherwise read alphabetically.
        ``first`` names a subfolder to read before the rest; it may change during a run.
        More than one of ``workers`` uses separate processes, each with its own OCR
        model, and leaves ``engine`` unused.
        """

        self.batch = batch
        self.should_stop = should_stop
        self.order = order
        self.first = first
        self.workers = workers
        self.config = config or AppConfig()
        try:
            self.methods = tuple(
                PreprocessingMethod(method).value
                for method in batch.preprocessing_methods
            )
        except ValueError as error:
            choices = ", ".join(item.value for item in PreprocessingMethod)
            raise BatchError(f"{error}; choose from: {choices}.") from error
        self.engine = engine or PaddleOCREngine(self.config.ocr)
        self._preprocessor = Preprocessor(self.config.preprocessing)
        self._quality = QualityAnalyzer(self.config.quality_thresholds)
        self.input_dir = Path(batch.input_dir).resolve()
        self.output_dir = Path(batch.output_dir).resolve()

    def run(self) -> BatchSummary:
        """Process every pending image and return statistics for the folder.

        Ctrl+C stops the run and returns an ``INTERRUPTED`` summary. Other
        unexpected errors also save what is finished, and are then re-raised.
        """

        if not self.input_dir.is_dir():
            raise BatchError(f"Input folder does not exist: {self.input_dir}")
        if self.output_dir.is_relative_to(self.input_dir):
            raise BatchError("The output folder must be outside the input folder.")
        # Read ground truth first so a bad file is reported before hours of OCR.
        ground_truth = (
            load_ground_truth(self.batch.ground_truth_path)
            if self.batch.ground_truth_path is not None
            else None
        )
        self._check_existing_output()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with _exclusive_lock(self.output_dir / LOCK_FILE):
            self._prepare_output()
            with _log_to_file(self.output_dir / LOG_FILE):
                return _Run(self, ground_truth).execute()

    def _check_existing_output(self) -> None:
        existing = [name for name in _RUN_FILES if (self.output_dir / name).exists()]
        if not existing or self.batch.overwrite:
            return
        if not self.batch.resume:
            raise BatchError(
                f"Output already exists in {self.output_dir} ({', '.join(existing)}). "
                "Resume that run, allow overwriting, or choose another output folder."
            )
        if MANIFEST_FILE not in existing:
            raise BatchError(
                f"Cannot resume: {self.output_dir} has {', '.join(existing)} "
                f"but no {MANIFEST_FILE}."
            )

    def _prepare_output(self) -> None:
        manifest = self.output_dir / MANIFEST_FILE
        if self.batch.overwrite:
            for name in _RUN_FILES:
                (self.output_dir / name).unlink(missing_ok=True)
        settings = self._settings()
        if not manifest.exists():
            _write_atomic(manifest, lambda file: _dump_json(settings, file))
            return
        try:
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            changed = sorted(
                key
                for key in settings.keys() | previous.keys()
                if settings.get(key) != previous.get(key)
            )
        except (OSError, ValueError, AttributeError) as error:
            raise BatchError(f"Cannot resume: {manifest} is unreadable.") from error
        if changed:
            raise BatchError(
                "Cannot resume with different settings, because results would not be "
                f"comparable. Changed: {', '.join(changed)}. "
                "Use another output folder or allow overwriting."
            )

    def _settings(self) -> dict[str, Any]:
        """Everything that affects results, in the form it has after JSON loading."""

        settings = {
            "input_dir": str(self.input_dir),
            "preprocessing_methods": self.methods,
            "preprocessing": asdict(self.config.preprocessing),
            "quality_thresholds": asdict(self.config.quality_thresholds),
            "ocr": asdict(self.config.ocr),
            "paddleocr_version": _package_version("paddleocr"),
            "paddlepaddle_version": _package_version("paddlepaddle"),
        }
        return json.loads(json.dumps(settings))

    def read_image(
        self, name: str, digest: str | None
    ) -> tuple[dict[str, Any], float | None]:
        """Read one image. The time is missing if it failed."""

        record = _new_record(name, digest, ImageStatus.COMPLETED)
        engine = self.engine
        model_was_loaded = engine.initialization_time is not None
        started = time.perf_counter()
        try:
            self._ocr_image(name, record)
        except BatchError:
            raise
        except Exception as error:
            logger.debug("Could not process %s", name, exc_info=True)
            record["error"] = f"{type(error).__name__}: {error}"
        if record["error"] or any(result["error"] for result in record["results"]):
            record["status"] = ImageStatus.FAILED.value
            return record, None
        seconds = time.perf_counter() - started
        if not model_was_loaded:
            seconds -= engine.initialization_time or 0.0
        return record, seconds

    def _ocr_image(self, name: str, record: dict[str, Any]) -> None:
        image = load_image(self.input_dir / name)
        report = self._quality.analyze(image)
        record["quality"] = {
            "label": report.image_quality.value,
            "width": report.width,
            "height": report.height,
            "brightness": report.brightness,
            "contrast": report.contrast,
            "blur_score": report.blur_score,
            "issues": list(report.issues),
        }
        for method in self.methods:
            result: dict[str, Any] = {
                "preprocessing_method": method,
                "text": "",
                "confidence": None,
                "regions": [],
                "processed_width": None,
                "processed_height": None,
                "processing_time_seconds": 0.0,
                "error": None,
            }
            record["results"].append(result)
            try:
                # The engine copies its input, so the original needs no extra copy.
                variant = (
                    image
                    if method == PreprocessingMethod.ORIGINAL.value
                    else self._preprocessor.apply(image, method)
                )
            except PreprocessingError as error:
                result["error"] = f"Preprocessing failed: {error}"
                continue
            result["processed_height"], result["processed_width"] = variant.shape[:2]
            output = self.engine.process(variant, name, method)
            del variant
            if output.error_info and self.engine.initialization_time is None:
                # Every image would fail the same way, so stop without recording it.
                raise BatchError(output.error_info)
            result.update(
                text=output.extracted_text,
                confidence=output.confidence,
                regions=[asdict(region) for region in output.regions],
                processing_time_seconds=output.processing_time,
                error=output.error_info,
            )


def _new_record(name: str, digest: str | None, status: ImageStatus) -> dict[str, Any]:
    return {
        "image_name": name,
        "status": status.value,
        "sha256": digest,
        "duplicate_of": None,
        "quality": None,
        "results": [],
        "error": None,
    }


_worker: BatchProcessor | None = None


def _start_worker(batch: BatchConfig, config: AppConfig) -> None:
    """Prepare a worker process with its own OCR model."""

    global _worker
    # The main process handles Ctrl+C, and workers must not outlive it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    if parent is not None:

        def follow_parent() -> None:
            parent.join()
            os._exit(1)

        threading.Thread(target=follow_parent, daemon=True).start()
    _worker = BatchProcessor(
        batch, config, PaddleOCREngine(config.ocr, _single_threaded_ocr)
    )


def _single_threaded_ocr(**options: Any) -> Any:
    """One thread per process gives the most images per minute."""

    from paddleocr import PaddleOCR

    return PaddleOCR(**options, cpu_threads=1)


def _read_in_worker(
    name: str, digest: str | None
) -> tuple[dict[str, Any], float | None]:
    assert _worker is not None
    return _worker.read_image(name, digest)


def default_workers() -> int:
    """Leave one processor and some memory free for everything else."""

    count = min((os.cpu_count() or 2) - 1, 8)
    try:
        with open("/proc/meminfo", encoding="ascii") as file:
            values = dict(line.split(":") for line in file)
        free_gb = int(values["MemAvailable"].split()[0]) / 1024**2
        count = min(count, int((free_gb - 1.5) / 0.6))
    except (OSError, KeyError, ValueError):
        # Not Linux, so free memory is unknown.
        count = min(count, 3)
    return max(1, count)


class _Run:
    """State for one execution of a ``BatchProcessor``."""

    def __init__(
        self, processor: BatchProcessor, ground_truth: GroundTruth | None
    ) -> None:
        self.processor = processor
        self.ground_truth = ground_truth
        self.started = time.perf_counter()
        self.files: list[str] = []
        self.pending: set[str] = set()
        self.processed = 0
        self.total = 0
        self.completed_images = 0
        self.completed_seconds = 0.0
        self.journal = _Journal(processor.output_dir / JOURNAL_FILE)

    def execute(self) -> BatchSummary:
        status = RunStatus.ABORTED
        try:
            self._process_all()
            status = RunStatus.COMPLETED
        except KeyboardInterrupt:
            status = RunStatus.INTERRUPTED
            logger.warning("Interrupted; saving finished results. Resume to continue.")
        except Exception:
            logger.exception("Batch run aborted; finished results are kept.")
            raise
        finally:
            self.journal.close()
            summary = self._finalize(status)
        return summary

    def _process_all(self) -> None:
        batch = self.processor.batch
        logger.info(
            "Batch started: input=%s output=%s methods=%s",
            self.processor.input_dir,
            self.processor.output_dir,
            ",".join(self.processor.methods),
        )
        self.files = _discover(self.processor.input_dir, batch.recursive)
        if self.processor.order is not None:
            self.files = self.processor.order(self.files)
        self.pending = set(self.files)
        plan = self._plan()
        self.pending = {name for name, _, _ in plan}
        logger.info(
            "Found %d files: %d already done, %d to process",
            len(self.files),
            len(self.files) - len(plan),
            len(plan),
        )
        missing = sorted(self.journal.entries.keys() - set(self.files))
        if missing:
            logger.warning(
                "%d recorded files are no longer in the input; their results are "
                "kept: %s",
                len(missing),
                ", ".join(missing),
            )
        self._checkpoint()

        self.total = len(plan)
        if self.processor.workers > 1 and plan:
            self._process_in_parallel(plan)
            return
        while plan:
            name, digest, duplicate_of = self._next(plan)
            record = self._without_ocr(name, digest, duplicate_of)
            if record is None:
                record, seconds = self.processor.read_image(name, digest)
                self._count(seconds)
            self._save(record)

    def _process_in_parallel(
        self, plan: list[tuple[str, str | None, str | None]]
    ) -> None:
        """Read images in worker processes. Only this process writes results."""

        workers = min(self.processor.workers, len(plan))
        logger.info("Reading with %d processes", workers)
        pool = ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_worker,
            initargs=(self.processor.batch, self.processor.config),
        )
        running: set[Future[tuple[dict[str, Any], float | None]]] = set()

        def collect(finished: Iterable[Future[Any]]) -> None:
            for future in finished:
                running.discard(future)
                record, seconds = future.result()
                self._count(seconds)
                self._save(record)

        try:
            try:
                while plan or running:
                    # One image waits per worker, so none is idle between images.
                    while plan and len(running) < workers * 2:
                        name, digest, duplicate_of = self._next(plan)
                        record = self._without_ocr(name, digest, duplicate_of)
                        if record is not None:
                            self._save(record)
                        else:
                            running.add(pool.submit(_read_in_worker, name, digest))
                    if running:
                        collect(wait(running, return_when=FIRST_COMPLETED).done)
            except KeyboardInterrupt:
                # Keep the images that are already being read.
                running = {future for future in running if not future.cancel()}
                collect(wait(running).done)
                raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _next(
        self, plan: list[tuple[str, str | None, str | None]]
    ) -> tuple[str, str | None, str | None]:
        processor = self.processor
        if processor.should_stop is not None and processor.should_stop():
            raise KeyboardInterrupt
        folder = processor.first() if processor.first is not None else None
        position = 0
        if folder:
            matches = (
                index
                for index, item in enumerate(plan)
                if item[0].startswith(f"{folder}/")
            )
            position = next(matches, 0)
        return plan.pop(position)

    def _count(self, seconds: float | None) -> None:
        if seconds is not None:
            self.completed_images += 1
            self.completed_seconds += seconds

    def _save(self, record: dict[str, Any]) -> None:
        self.journal.append(record)
        self.pending.discard(record["image_name"])
        self.processed += 1
        self._log_progress(self.processed, self.total, record)
        if self.processed % self.processor.config.batch_size == 0 and self.pending:
            self._checkpoint()

    def _plan(self) -> list[tuple[str, str | None, str | None]]:
        """Return (name, hash, duplicate_of) for each file that still needs work."""

        entries = self.journal.entries
        digests: dict[str, str | None] = {}
        for name in self.files:
            if _is_supported(name):
                digests[name] = _hash_file(self.processor.input_dir / name)

        def is_done(name: str) -> bool:
            entry = entries.get(name)
            return (
                entry is not None
                and entry.status == ImageStatus.COMPLETED.value
                and digests[name] is not None
                and entry.sha256 == digests[name]
            )

        # A finished copy stays the representative even if it sorts later.
        representatives: dict[str, str] = {}
        for name, digest in digests.items():
            if digest is not None and is_done(name):
                representatives.setdefault(digest, name)

        plan: list[tuple[str, str | None, str | None]] = []
        for name in self.files:
            entry = entries.get(name)
            if name not in digests:
                if entry is None or entry.status != ImageStatus.UNSUPPORTED.value:
                    plan.append((name, None, None))
                continue
            if is_done(name):
                continue
            digest = digests[name]
            duplicate_of = None
            if digest is not None and not self.processor.batch.process_duplicates:
                representative = representatives.setdefault(digest, name)
                if representative != name:
                    duplicate_of = representative
            if (
                duplicate_of is not None
                and entry is not None
                and entry.status == ImageStatus.DUPLICATE.value
                and (entry.sha256, entry.duplicate_of) == (digest, duplicate_of)
            ):
                continue
            plan.append((name, digest, duplicate_of))
        return plan

    def _without_ocr(
        self, name: str, digest: str | None, duplicate_of: str | None
    ) -> dict[str, Any] | None:
        """Return the record of a file that does not need reading."""

        if not _is_supported(name):
            record = _new_record(name, digest, ImageStatus.UNSUPPORTED)
            record["error"] = (
                f"Unsupported file extension: {Path(name).suffix or '<none>'}"
            )
            return record
        if duplicate_of is not None:
            original = self.journal.entries.get(duplicate_of)
            if original is not None and original.status != ImageStatus.FAILED.value:
                record = _new_record(name, digest, ImageStatus.DUPLICATE)
                record["duplicate_of"] = duplicate_of
                return record
            # The first copy failed, for example because it was deleted, or is still
            # being read: read this one.
        return None

    def _log_progress(self, position: int, total: int, record: dict[str, Any]) -> None:
        elapsed = time.perf_counter() - self.started
        remaining = elapsed / position * (total - position)
        detail = ""
        if record["duplicate_of"]:
            detail = f" (same content as {record['duplicate_of']})"
        errors = [record["error"]] + [
            f"{result['preprocessing_method']}: {result['error']}"
            for result in record["results"]
            if result["error"]
        ]
        errors = [error for error in errors if error]
        if errors:
            detail = f" ({'; '.join(errors)})"
        logger.log(
            logging.WARNING if errors else logging.INFO,
            "[%d/%d %3d%%] %s %s%s | elapsed %s, about %s left",
            position,
            total,
            position * 100 // total,
            record["status"],
            record["image_name"],
            detail,
            _duration(elapsed),
            _duration(remaining),
        )

    def _checkpoint(self) -> None:
        """Refresh the status file; losing this is harmless, so never stop for it."""

        try:
            self._write_summary(self._summary(RunStatus.RUNNING, "PENDING"))
        except OSError as error:
            logger.warning("Could not update %s: %s", SUMMARY_FILE, error)

    def _finalize(self, status: RunStatus) -> BatchSummary:
        output = self.processor.output_dir
        # An interruption may have landed between a write and its bookkeeping.
        known = self.journal.entries
        self.journal.reload()
        for name, entry in self.journal.entries.items():
            if name in self.pending and entry != known.get(name):
                self.pending.discard(name)
                self.processed += 1
        problems: list[str] = []
        for name, writer in (
            (CSV_FILE, self._write_csv),
            (JSON_FILE, self._write_json),
            (ERRORS_FILE, self._write_errors),
        ):
            try:
                # The byte-order mark lets Excel recognize UTF-8.
                encoding = "utf-8-sig" if name.endswith(".csv") else "utf-8"
                _write_atomic(output / name, writer, encoding)
            except OSError as error:
                problems.append(f"{name}: {error}")
        evaluation = "NOT_REQUESTED"
        if self.ground_truth is not None:
            evaluation = "SKIPPED_RUN_INCOMPLETE"
            if status is RunStatus.COMPLETED:
                try:
                    evaluation = self._evaluate(self.ground_truth)
                except OSError as error:
                    evaluation = "REPORT_NOT_SAVED"
                    problems.append(f"{EVALUATION_NAME}: {error}")
        summary = self._summary(status, evaluation)
        try:
            self._write_summary(summary)
        except OSError as error:
            problems.append(f"{SUMMARY_FILE}: {error}")

        logger.info(
            "Batch %s in %s: %s; %d pending",
            status.value,
            _duration(summary.elapsed_seconds),
            ", ".join(
                f"{count} {name}" for name, count in summary.status_counts.items()
            ),
            summary.pending_files,
        )
        if problems:
            message = (
                "Some output files could not be written. Close any program using them "
                f"and resume; finished OCR is safe in {JOURNAL_FILE}. "
                + "; ".join(problems)
            )
            logger.error(message)
            if status is not RunStatus.ABORTED:
                raise BatchError(message)
        return summary

    def _summary(self, status: RunStatus, evaluation: str) -> BatchSummary:
        entries = self.journal.entries
        statuses = Counter(entry.status for entry in entries.values())
        qualities = Counter(
            entry.quality_label for entry in entries.values() if entry.quality_label
        )
        by_method: dict[str, list[tuple[float, bool, bool]]] = defaultdict(list)
        for entry in entries.values():
            for method, seconds, has_text, failed in entry.results:
                by_method[method].append((seconds, has_text, failed))
        statistics = {}
        for method in self.processor.methods:
            results = by_method[method]
            times = [seconds for seconds, _, failed in results if not failed]
            statistics[method] = {
                "results": len(results),
                "failed": sum(failed for _, _, failed in results),
                "no_text_found": sum(
                    not has_text and not failed for _, has_text, failed in results
                ),
                "total_ocr_seconds": sum(times),
                "mean_ocr_seconds": sum(times) / len(times) if times else None,
            }
        return BatchSummary(
            run_status=status,
            input_dir=str(self.processor.input_dir),
            output_dir=str(self.processor.output_dir),
            preprocessing_methods=self.processor.methods,
            batch_size=self.processor.config.batch_size,
            discovered_files=len(self.files),
            pending_files=len(self.pending),
            reused_files=len(self.files) - len(self.pending) - self.processed,
            processed_this_run=self.processed,
            no_longer_in_input=len(entries.keys() - set(self.files)),
            status_counts={
                item.value: statuses[item.value] for item in ImageStatus
            },
            quality_counts=dict(sorted(qualities.items())),
            method_statistics=statistics,
            elapsed_seconds=time.perf_counter() - self.started,
            model_initialization_seconds=self.processor.engine.initialization_time,
            average_seconds_per_completed_image=(
                self.completed_seconds / self.completed_images
                if self.completed_images
                else None
            ),
            evaluation=evaluation,
        )

    def _write_summary(self, summary: BatchSummary) -> None:
        _write_atomic(
            self.processor.output_dir / SUMMARY_FILE,
            lambda file: _dump_json(asdict(summary), file),
        )

    def _write_csv(self, file: TextIO) -> None:
        writer = csv.DictWriter(file, _CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for record in self.journal.records():
            quality = record["quality"] or {}
            common = {
                "image_name": record["image_name"],
                "status": record["status"],
                "sha256": record["sha256"],
                "duplicate_of": record["duplicate_of"],
                "quality_label": quality.get("label"),
                **{
                    key: quality.get(key)
                    for key in ("width", "height", "brightness", "contrast", "blur_score")
                },
            }
            for result in record["results"]:
                writer.writerow(
                    {
                        **common,
                        "preprocessing_method": result["preprocessing_method"],
                        "text": result["text"],
                        "confidence": result["confidence"],
                        "region_count": len(result["regions"]),
                        "processing_time_seconds": result["processing_time_seconds"],
                        "error": result["error"] or record["error"],
                    }
                )
            if not record["results"]:
                writer.writerow({**common, "error": record["error"]})

    def _write_json(self, file: TextIO) -> None:
        separator = "[\n"
        for record in self.journal.records():
            file.write(separator)
            json.dump(record, file, ensure_ascii=False)
            separator = ",\n"
        file.write("[]\n" if separator == "[\n" else "\n]\n")

    def _write_errors(self, file: TextIO) -> None:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("image_name", "status", "preprocessing_method", "error"))
        for record in self.journal.records():
            if record["error"]:
                writer.writerow(
                    (record["image_name"], record["status"], "", record["error"])
                )
            for result in record["results"]:
                if result["error"]:
                    writer.writerow(
                        (
                            record["image_name"],
                            record["status"],
                            result["preprocessing_method"],
                            result["error"],
                        )
                    )

    def _evaluate(self, ground_truth: GroundTruth) -> str:
        report = evaluate(
            predictions_from_records(self.journal.records(), self.processor.methods),
            ground_truth,
            self.processor.config.evaluation,
        )
        write_report(
            report,
            self.processor.output_dir,
            EVALUATION_NAME,
            overwrite=self.processor.batch.resume or self.processor.batch.overwrite,
        )
        return "REPORT_WRITTEN" if report.samples else "NO_VERIFIED_IMAGES"


def predictions_from_records(
    records: Iterable[dict[str, Any]], methods: Sequence[str]
) -> Iterator[OCRPrediction]:
    """Yield OCR output, counting failed images against every method."""

    for record in records:
        if record["status"] not in (
            ImageStatus.COMPLETED.value,
            ImageStatus.FAILED.value,
        ):
            continue
        results = {
            result["preprocessing_method"]: result for result in record["results"]
        }
        quality = record["quality"] or {"label": "INVALID"}
        for method in methods:
            result = results.get(method, {})
            yield OCRPrediction(
                image_name=record["image_name"],
                text=result.get("text", ""),
                preprocessing_method=method,
                quality_label=quality["label"],
                confidence=result.get("confidence"),
                error=result.get("error") or record["error"],
            )


class _Journal:
    """Append-only results file; the last record for an image is the current one."""

    def __init__(self, path: Path, read_only: bool = False) -> None:
        self.path = path
        self.read_only = read_only
        self.entries: dict[str, _Entry] = {}
        self.reload()
        if not read_only:
            self._file = path.open("ab", buffering=0)

    def reload(self) -> None:
        """Index the file, dropping a final line cut short by a crash."""

        self.entries = {}
        if not self.path.exists():
            return
        offset = 0
        with self.path.open("rb") as file:
            for line in file:
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("incomplete line")
                    record = json.loads(line)
                    self.entries[record["image_name"]] = _entry(record, offset)
                except (ValueError, KeyError, TypeError) as error:
                    if file.read(1):
                        raise BatchError(
                            f"{self.path} is damaged at byte {offset}; "
                            "it was not changed."
                        ) from error
                    break
                offset += len(line)
            else:
                return
        if self.read_only:
            return
        logger.warning("Removing an incomplete final record from %s", self.path.name)
        with self.path.open("r+b") as file:
            file.truncate(offset)

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, allow_nan=False).encode("ascii") + b"\n"
        offset = self._file.seek(0, os.SEEK_END)
        if self._file.write(line) != len(line):
            raise OSError(f"Could not write a full record to {self.path}")
        os.fsync(self._file.fileno())
        self.entries[record["image_name"]] = _entry(record, offset)

    def record(self, name: str) -> dict[str, Any]:
        """Read the current record for one image."""

        with self.path.open("rb") as file:
            file.seek(self.entries[name].offset)
            return json.loads(file.readline())

    def records(self) -> Iterator[dict[str, Any]]:
        """Yield current records by image name, reading one at a time from disk."""

        if not self.entries:
            return
        with self.path.open("rb") as file:
            for name in sorted(self.entries):
                file.seek(self.entries[name].offset)
                yield json.loads(file.readline())

    def close(self) -> None:
        self._file.close()


def _entry(record: dict[str, Any], offset: int) -> _Entry:
    return _Entry(
        offset=offset,
        status=record["status"],
        sha256=record["sha256"],
        duplicate_of=record["duplicate_of"],
        quality_label=(record["quality"] or {}).get("label"),
        results=tuple(
            (
                result["preprocessing_method"],
                result["processing_time_seconds"],
                bool(result["text"]),
                bool(result["error"]),
            )
            for result in record["results"]
        ),
    )


def _discover(root: Path, recursive: bool) -> list[str]:
    """List non-hidden files as sorted paths relative to the input folder."""

    def report(error: OSError) -> None:
        logger.warning("Could not read folder: %s", error)

    names: list[str] = []
    hidden = 0
    for folder, subfolders, files in os.walk(root, onerror=report):
        if not recursive and subfolders:
            logger.warning(
                "Not searching %d subfolders; enable recursive to include them.",
                len(subfolders),
            )
            subfolders.clear()
        hidden += sum(name.startswith(".") for name in (*files, *subfolders))
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        names += [
            (Path(folder) / name).relative_to(root).as_posix()
            for name in files
            if not name.startswith(".")
        ]
    if hidden:
        logger.info("Ignored %d hidden files or folders", hidden)
    return sorted(names)


def _is_supported(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _hash_file(path: Path) -> str | None:
    """Return the SHA-256 of a file, or ``None`` if loading should report why not."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as file:
            while chunk := file.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
    except OSError as error:
        logger.warning("Could not hash %s: %s", path, error)
        return None
    return digest.hexdigest()


def _write_atomic(
    path: Path, write: Callable[[TextIO], None], encoding: str = "utf-8"
) -> None:
    """Replace a file only once its new content is completely on disk."""

    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open(
            "w", encoding=encoding, errors="backslashreplace", newline=""
        ) as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        _retry_while_open(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def _retry_while_open(action: Callable[[], Any], seconds: float = 5.0) -> None:
    """Wait for brief readers: Windows cannot replace or delete an open file."""

    deadline = time.monotonic() + seconds
    while True:
        try:
            action()
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def _dump_json(data: Any, file: TextIO) -> None:
    json.dump(data, file, ensure_ascii=False, indent=2)
    file.write("\n")


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    """Stop two runs sharing an output folder; the OS frees the lock on a crash."""

    with path.open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise BatchError(
                f"Another batch run is already using {path.parent}"
            ) from error
        try:
            yield
        finally:
            if os.name == "nt":
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def _log_to_file(path: Path) -> Iterator[None]:
    package_logger = logging.getLogger("roadsign_ocr")
    previous_level = package_logger.level
    handler = logging.FileHandler(path, encoding="utf-8", errors="backslashreplace")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    package_logger.addHandler(handler)
    if not package_logger.isEnabledFor(logging.INFO):
        package_logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        package_logger.setLevel(previous_level)
        package_logger.removeHandler(handler)
        handler.close()


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _duration(seconds: float) -> str:
    minutes, second = divmod(round(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02d}:{second:02d}"
