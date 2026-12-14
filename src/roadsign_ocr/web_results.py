"""Read runs, reports, and images for the web API, and store manual corrections."""

import csv
import io
import logging
import threading
import zipfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from roadsign_ocr.batch import JOURNAL_FILE, ImageStatus, _dump_json, _hash_file, _write_atomic
from roadsign_ocr.config import AppConfig, ReportConfig
from roadsign_ocr.evaluation import (
    BASELINE_METHOD,
    GROUND_TRUTH_COLUMNS,
    EvaluationError,
    GroundTruth,
    load_ground_truth,
)
from roadsign_ocr.image_loader import load_image
from roadsign_ocr.jobs import (
    _IDENTIFIER,
    JobConflict,
    JobManager,
    JobNotFound,
    _modified,
    _read_json,
)
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.reporting import (
    REPORT_FILE,
    REPORT_JSON_FILE,
    REVIEW_CSV_FILE,
    SUMMARY_CSV_FILE,
    BatchData,
    generate_report,
    read_batch,
    saved_preprocessor,
)
from roadsign_ocr.uploads import jpeg_preview

logger = logging.getLogger(__name__)

DOWNLOADS = {
    "csv": SUMMARY_CSV_FILE,
    "json": REPORT_JSON_FILE,
    "markdown": REPORT_FILE,
    "review": REVIEW_CSV_FILE,
}
_CACHED_RUNS = 8


class RunResults:
    """Read-only views of batch results. Accuracy always comes from ``evaluate``."""

    def __init__(self, config: AppConfig, jobs: JobManager) -> None:
        self.config = config
        self.jobs = jobs
        self.ground_truth_path = config.ground_truth_dir / "ground_truth.csv"
        self._cache: OrderedDict[tuple, tuple[Any, BatchData]] = OrderedDict()
        self._lock = threading.Lock()

    def read(self, batch_id: str) -> tuple[Any, BatchData]:
        """Return a run's journal and collected data, cached until a file changes."""

        folder = self.jobs.run_folder(batch_id)
        key = (
            str(folder),
            _stamp(folder / JOURNAL_FILE),
            _stamp(folder / "summary.json"),
            _stamp(self.ground_truth_path),
        )
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        result = read_batch(
            folder,
            self._usable_ground_truth(),
            ReportConfig.review_confidence_below,
            self.config,
        )
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > _CACHED_RUNS:
                self._cache.popitem(last=False)
        return result

    def latest(self) -> str | None:
        """Return the newest run that has results."""

        for run in self.jobs.list_runs():
            if self._has_results(run["job_id"]):
                return run["job_id"]
        return None

    def _has_results(self, batch_id: str) -> bool:
        try:
            self.jobs.run_folder(batch_id)
        except JobNotFound:
            return False
        return True

    def dashboard(self) -> dict[str, Any]:
        """Add up every run. An image included in two runs is counted twice."""

        totals: Counter[str] = Counter()
        qualities: Counter[str] = Counter()
        seconds = 0.0
        timed = 0
        damaged: list[str] = []
        runs = self.jobs.list_runs()
        for run in runs:
            try:
                _, data = self.read(run["job_id"])
            except JobNotFound:
                continue
            except RuntimeError as error:
                logger.warning("Could not read run %s: %s", run["job_id"], error)
                damaged.append(run["job_id"])
                continue
            completed = data.status_counts[ImageStatus.COMPLETED.value]
            failed = data.status_counts[ImageStatus.FAILED.value]
            empty = Counter(item.image_name for item in data.unreadable)
            # Unreadable here means that no method found any text.
            unreadable = sum(count == len(data.methods) for count in empty.values())
            totals.update(
                processed=completed + failed,
                successful=completed - unreadable,
                failed=failed,
                unreadable=unreadable,
                duplicates=data.status_counts[ImageStatus.DUPLICATE.value],
                manual_review=len(data.review),
            )
            qualities.update(data.quality_counts)
            for item in data.summaries:
                if item.timing:
                    seconds += item.timing.total
                    timed += item.timing.count
        latest = next(
            (
                run["job_id"]
                for run in runs
                if run["job_id"] not in damaged and self._has_results(run["job_id"])
            ),
            None,
        )
        names = ("processed", "successful", "failed", "unreadable", "duplicates", "manual_review")
        return {
            "runs": len(runs),
            "unreadable_runs": damaged,
            **{name: totals[name] for name in names},
            "quality_counts": dict(qualities.most_common()),
            "average_ocr_seconds": seconds / timed if timed else None,
            "evaluation": self._evaluation(latest),
            "recent_runs": runs[:5],
        }

    def evaluation(self, batch_id: str | None) -> dict[str, Any]:
        """Describe accuracy for one run, or say exactly why there is none."""

        return self._evaluation(batch_id or self.latest())

    def _evaluation(self, chosen: str | None) -> dict[str, Any]:
        truth, problem = self._ground_truth()
        result: dict[str, Any] = {
            "status": "NOT_CALCULATED",
            "message": "",
            "batch_id": chosen,
            "ground_truth": {
                "file": "data/ground_truth/ground_truth.csv",
                "entries": len(truth.entries) if truth else 0,
                "issues": [asdict(issue) for issue in truth.issues] if truth else [],
            },
        }
        if chosen is not None:
            _, data = self.read(chosen)
        if problem is not None:
            return {**result, "status": "INVALID_GROUND_TRUTH", "message": problem}
        if truth is None:
            return {
                **result,
                "status": "NO_GROUND_TRUTH",
                "message": "Accuracy is not available: there is no verified ground truth.",
            }
        if chosen is None:
            return {**result, "message": "No batch has been run yet."}
        evaluation = data.evaluation
        if evaluation is None or not evaluation.samples:
            return {
                **result,
                "message": "No processed image has usable ground truth. Image names "
                "must match exactly.",
            }
        return {
            **result,
            "status": "CALCULATED",
            "message": f"Based on {evaluation.evaluated_images} images with ground truth.",
            "evaluated_images": evaluation.evaluated_images,
            "by_method": [asdict(item) for item in evaluation.by_method],
            "by_quality": [asdict(item) for item in evaluation.by_quality],
            "comparisons": [asdict(item) for item in evaluation.comparisons],
        }

    def review(self, batch_id: str | None, offset: int, limit: int) -> dict[str, Any]:
        """List flagged images, with the stored OCR output for each."""

        chosen = batch_id or self.latest()
        if chosen is None:
            return {"batch_id": None, "total": 0, "items": [], "corrected": 0}
        journal, data = self.read(chosen)
        corrections = self.corrections(chosen)
        items = []
        for item in data.review[offset : offset + limit]:
            record = journal.record(item.image_name)
            items.append(
                {
                    "image_name": item.image_name,
                    "quality_label": item.quality_label,
                    "reasons": item.reasons,
                    "error": record["error"],
                    "results": record["results"],
                    "correction": corrections.get(item.image_name),
                }
            )
        return {
            "batch_id": chosen,
            "review_confidence_below": ReportConfig.review_confidence_below,
            "total": len(data.review),
            "corrected": sum(item.image_name in corrections for item in data.review),
            "items": items,
        }

    def image(self, batch_id: str, name: str, method: str) -> bytes:
        """Recreate one image as OCR saw it. Only files listed in the run are served."""

        journal, data = self.read(batch_id)
        if name not in journal.entries:
            raise JobNotFound("This image is not part of the run.")
        input_dir = Path(data.settings["input_dir"]).resolve()
        source = (input_dir / name).resolve()
        allowed = (self.config.project_root / "data").resolve()
        if not source.is_relative_to(allowed) or not source.is_relative_to(input_dir):
            raise PermissionError(
                "Images outside the project's data folder are not shown in the browser."
            )
        if not source.is_file():
            raise JobNotFound("The original image is no longer available.")
        if _hash_file(source) != journal.entries[name].sha256:
            raise JobConflict("The original image has changed since OCR was run.")
        image = load_image(source)
        if method != BASELINE_METHOD:
            image = saved_preprocessor(data.settings).apply(image, method)
        return jpeg_preview(PaddleOCREngine._prepare_input(image))

    def corrections(self, batch_id: str) -> dict[str, Any]:
        self.jobs.run_folder(batch_id)
        return _read_json(self._correction_file(batch_id))

    def save_correction(self, batch_id: str, name: str, text: str) -> dict[str, Any]:
        """Record what a person typed. Ground truth is never changed here."""

        journal, _ = self.read(batch_id)
        if name not in journal.entries:
            raise JobNotFound("This image is not part of the run.")
        correction = {
            "text": text,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        path = self._correction_file(batch_id)
        with self._lock:
            corrections = _read_json(path)
            if not corrections and path.exists() and path.stat().st_size > 3:
                raise JobConflict("The saved corrections could not be read, so nothing changed.")
            corrections[name] = correction
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(path, lambda file: _dump_json(corrections, file))
        return correction

    def corrections_csv(self, batch_id: str) -> str:
        """Export corrections in the ground-truth format, for a person to check."""

        corrections = self.corrections(batch_id)
        if not corrections:
            raise JobNotFound("No corrections have been saved for this run.")
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(GROUND_TRUTH_COLUMNS)
        writer.writerows((name, corrections[name]["text"]) for name in sorted(corrections))
        return output.getvalue()

    def _correction_file(self, batch_id: str) -> Path:
        return self.config.project_root / "data" / "corrections" / f"{batch_id}.json"

    def _ground_truth(self) -> tuple[GroundTruth | None, str | None]:
        if not self.ground_truth_path.is_file():
            return None, None
        try:
            return load_ground_truth(self.ground_truth_path), None
        except EvaluationError as error:
            return None, str(error)

    def _usable_ground_truth(self) -> GroundTruth | None:
        return self._ground_truth()[0]


class ReportManager:
    """Build reports one at a time and serve only the files they list."""

    def __init__(self, config: AppConfig, jobs: JobManager, results: RunResults) -> None:
        self.config = config
        self.jobs = jobs
        self.results = results
        self._building: set[str] = set()
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="report")

    def build(self, batch_id: str, overwrite: bool) -> dict[str, Any]:
        """Start building; the report has the same identifier as its batch."""

        self.jobs.run_folder(batch_id)
        if self.jobs.describe(batch_id)["status"] in ("QUEUED", "RUNNING", "STOPPING"):
            raise JobConflict("Wait for the batch to finish, or stop it first.")
        if self._folder(batch_id).exists() and not overwrite:
            raise JobConflict("This batch already has a report. Confirm to replace it.")
        with self._lock:
            if batch_id in self._building:
                raise JobConflict("This report is already being built.")
            self._building.add(batch_id)
            self._errors.pop(batch_id, None)
        self._worker.submit(self._build, batch_id, overwrite)
        return self.describe(batch_id)

    def build_if_missing(self, batch_id: str) -> None:
        """Create the first report for a finished batch, never replacing one."""

        try:
            self.build(batch_id, overwrite=False)
        except (JobConflict, RuntimeError) as error:
            logger.info("No automatic report for %s: %s", batch_id, error)

    def list_reports(self) -> list[dict[str, Any]]:
        with self._lock:
            names = self._building | self._errors.keys()
        names |= {
            path.parent.name
            for path in self.config.reports_dir.glob(f"*/{REPORT_JSON_FILE}")
            if _IDENTIFIER.fullmatch(path.parent.name)
        }
        reports = [self.describe(name) for name in names]
        return sorted(
            reports, key=lambda item: (item["created_at"] or "~", item["report_id"]), reverse=True
        )

    def describe(self, report_id: str) -> dict[str, Any]:
        with self._lock:
            building = report_id in self._building
            error = self._errors.get(report_id)
        path = self._folder(report_id) / REPORT_JSON_FILE
        exists = path.is_file()
        if not (building or error or exists):
            raise JobNotFound(f"No report found for {report_id!r}.")
        content = _read_json(path) if exists else {}
        try:
            journal = self.jobs.run_folder(report_id) / JOURNAL_FILE
        except JobNotFound:
            journal = None
        # Compared by content: copying a file on Windows keeps its old modified time.
        truth = self.results.ground_truth_path
        truth_hash = _hash_file(truth) if truth.is_file() else None
        return {
            "report_id": report_id,
            "status": "BUILDING" if building else "FAILED" if error else "READY",
            "error": error,
            "created_at": _modified(path) if exists else None,
            "available": exists,
            "has_batch": journal is not None,
            "outdated": exists
            and (
                content.get("accuracy", {}).get("ground_truth_sha256") != truth_hash
                or (
                    journal is not None
                    and journal.is_file()
                    and journal.stat().st_mtime > path.stat().st_mtime
                )
            ),
            "run_status": content.get("run_status"),
            "accuracy_status": content.get("accuracy", {}).get("status"),
            "methods": [item["preprocessing_method"] for item in content.get("methods", [])],
        }

    def content(self, report_id: str) -> dict[str, Any]:
        report = self.describe(report_id)
        if not report["available"]:
            return {**report, "content": None}
        return {**report, "content": _read_json(self._folder(report_id) / REPORT_JSON_FILE)}

    def file(self, report_id: str, name: str) -> Path:
        """Return a file only if the report lists it and it is inside the report."""

        folder = self._folder(report_id)
        if name in self._files(folder):
            path = (folder / name).resolve()
            if path.is_relative_to(folder.resolve()) and path.is_file():
                return path
        raise JobNotFound("The report does not contain this file.")

    def write_zip(self, report_id: str, target: Path) -> None:
        folder = self._folder(report_id)
        names = self._files(folder)
        if not names:
            raise JobNotFound(f"No report found for {report_id!r}.")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(self.file(report_id, name), name)

    def close(self) -> None:
        self._worker.shutdown(wait=True, cancel_futures=True)

    def _build(self, batch_id: str, overwrite: bool) -> None:
        error = None
        try:
            truth = self.results.ground_truth_path
            generate_report(
                ReportConfig(
                    batch_dir=self.jobs.run_folder(batch_id),
                    output_dir=self._folder(batch_id),
                    ground_truth_path=truth if truth.is_file() else None,
                    overwrite=overwrite,
                ),
                self.config,
            )
        except Exception as problem:
            logger.exception("Could not build the report for %s", batch_id)
            error = str(problem)
        with self._lock:
            self._building.discard(batch_id)
            if error is not None:
                self._errors[batch_id] = error

    def _files(self, folder: Path) -> list[str]:
        files = _read_json(folder / REPORT_JSON_FILE).get("files", [])
        return [name for name in files if isinstance(name, str)]

    def _folder(self, report_id: str) -> Path:
        if not _IDENTIFIER.fullmatch(report_id):
            raise JobNotFound(f"No report found for {report_id!r}.")
        return self.config.reports_dir / report_id


def hide_paths(value: Any, *folders: str) -> Any:
    """Remove local folder names from text that is sent to the browser."""

    if isinstance(value, str):
        for folder in folders:
            for separator in ("\\", "/"):
                value = value.replace(folder + separator, "")
            value = value.replace(folder, ".")
        return value
    if isinstance(value, dict):
        return {key: hide_paths(item, *folders) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [hide_paths(item, *folders) for item in value]
    return value


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_mtime_ns, status.st_size
