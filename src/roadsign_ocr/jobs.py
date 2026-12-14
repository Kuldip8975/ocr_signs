"""Background work for the web API, built on the existing batch and report code."""

import json
import logging
import re
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from roadsign_ocr.batch import (
    LOCK_FILE,
    MANIFEST_FILE,
    SUMMARY_FILE,
    BatchError,
    BatchProcessor,
    ImageStatus,
    RunStatus,
    _exclusive_lock,
)
from roadsign_ocr.config import AppConfig, BatchConfig
from roadsign_ocr.ocr_engine import OCRResult, PaddleOCREngine

logger = logging.getLogger(__name__)

JOB_FILE = "job.json"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
_STAGING_PREFIX = ".staging-"
_STALE_STAGING_SECONDS = 3600


class JobNotFound(LookupError):
    """No job or run has the requested identifier."""


class JobConflict(RuntimeError):
    """The job is not in a state that allows the request."""


class SharedEngine(PaddleOCREngine):
    """The process's only OCR engine, safe to call from several threads.

    Model loading and inference all happen on one thread. A request made while a
    batch is running therefore waits for the current image, not the whole batch.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr")

    def process(
        self,
        image: np.ndarray | str | Path | None,
        image_name: str | None = None,
        preprocessing_method: str | None = None,
    ) -> OCRResult:
        return self._thread.submit(
            super().process, image, image_name, preprocessing_method
        ).result()

    def close(self) -> None:
        self._thread.shutdown(wait=True, cancel_futures=True)


@dataclass
class _ActiveJob:
    status: str = "QUEUED"
    stop: threading.Event = field(default_factory=threading.Event)
    future: Future[None] | None = None


class JobManager:
    """Run uploaded batches one at a time and describe every run on disk.

    Uploads are kept in ``data/uploads`` because resuming and reviewing need the
    original images. Results are ordinary batch folders in ``outputs/batch-web``.
    """

    def __init__(
        self,
        config: AppConfig,
        engine: PaddleOCREngine,
        on_completed: Callable[[str], None] | None = None,
    ) -> None:
        # A status update after each image gives the browser live progress.
        self.config = replace(config, batch_size=1)
        self.uploads = config.project_root / "data" / "uploads"
        self.results = config.output_dir / "batch-web"
        self._engine = engine
        self._on_completed = on_completed
        self._active: dict[str, _ActiveJob] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch")

    def new_staging_folder(self) -> Path:
        """Create a hidden folder that becomes a job only when its upload is complete."""

        self.uploads.mkdir(parents=True, exist_ok=True)
        job_id = f"job-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        folder = self.uploads / f"{_STAGING_PREFIX}{job_id}"
        (folder / "images").mkdir(parents=True)
        return folder

    def create(
        self,
        staging: Path,
        methods: Sequence[str],
        process_duplicates: bool,
        file_count: int,
    ) -> str:
        job_id = staging.name.removeprefix(_STAGING_PREFIX)
        details = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "preprocessing_methods": list(methods),
            "process_duplicates": process_duplicates,
            "file_count": file_count,
        }
        (staging / JOB_FILE).write_text(json.dumps(details, indent=2), encoding="utf-8")
        staging.rename(self.uploads / job_id)
        self._submit(job_id)
        return job_id

    def stop(self, job_id: str) -> None:
        """Stop after the current image; everything finished so far is kept."""

        self._require_web_job(job_id)
        with self._lock:
            job = self._active.get(job_id)
            if job is None:
                raise JobConflict("This job is not running.")
            job.stop.set()
            if job.future is not None and job.future.cancel():
                del self._active[job_id]
            else:
                job.status = "STOPPING"

    def resume(self, job_id: str) -> None:
        self._require_web_job(job_id)
        status = self.describe(job_id)
        if not status["can_resume"]:
            raise JobConflict(
                "This job is already running."
                if status["status"] in ("QUEUED", "RUNNING", "STOPPING")
                else "This job has nothing left to process."
            )
        self._submit(job_id)

    def list_runs(self) -> list[dict[str, Any]]:
        """Describe web jobs and command-line runs, newest first."""

        identifiers = {
            path.parent.name for path in self.uploads.glob(f"job-*/{JOB_FILE}")
        } | {
            path.parent.name
            for root in (self.results, self.config.output_dir)
            for path in root.glob(f"*/{MANIFEST_FILE}")
            if _IDENTIFIER.fullmatch(path.parent.name)
        }
        runs = [self.describe(identifier) for identifier in identifiers]
        return sorted(
            runs, key=lambda run: (run["created_at"], run["job_id"]), reverse=True
        )

    def run_folder(self, identifier: str) -> Path:
        """Return the results folder of a run that has started."""

        if _IDENTIFIER.fullmatch(identifier):
            for root in (self.results, self.config.output_dir):
                folder = root / identifier
                if (folder / MANIFEST_FILE).is_file():
                    return folder
        raise JobNotFound(f"No batch results found for {identifier!r}.")

    def describe(self, identifier: str) -> dict[str, Any]:
        details = self._job_details(identifier)
        if details is None:
            folder = self.run_folder(identifier)
            settings = _read_json(folder / MANIFEST_FILE)
            details = {
                "created_at": _modified(folder / MANIFEST_FILE),
                "preprocessing_methods": settings.get("preprocessing_methods", []),
                "file_count": 0,
            }
            source = "command_line"
        else:
            folder = self.results / identifier
            source = "web"
        with self._lock:
            job = self._active.get(identifier)
            active_status = job.status if job else None
            error = self._errors.get(identifier)
        # Read after the active status, so a job that just ended is not "unfinished".
        summary = _read_json(folder / SUMMARY_FILE)

        status = active_status or summary.get("run_status")
        if active_status is None and status in (None, RunStatus.RUNNING.value):
            # Nothing here is running it: either another process is, or it was killed.
            status = (
                RunStatus.RUNNING.value
                if status and _is_locked(folder)
                else RunStatus.INTERRUPTED.value
            )
        counts = summary.get("status_counts", {})
        total = summary.get("discovered_files") or details["file_count"]
        pending = summary.get("pending_files", total) if summary else total
        failed = counts.get(ImageStatus.FAILED.value, 0)
        average = summary.get("average_seconds_per_completed_image")
        is_web = source == "web"
        return {
            "job_id": identifier,
            "source": source,
            "status": status,
            "created_at": details["created_at"],
            "preprocessing_methods": details["preprocessing_methods"],
            "total_files": total,
            "pending_files": pending,
            "completed": counts.get(ImageStatus.COMPLETED.value, 0),
            "failed": failed,
            "duplicates": counts.get(ImageStatus.DUPLICATE.value, 0),
            "unsupported": counts.get(ImageStatus.UNSUPPORTED.value, 0),
            "percent": round(100 * (total - pending) / total) if total else 0,
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "average_seconds_per_image": average,
            "estimated_seconds_left": average * pending if average and pending else None,
            "error": error,
            "can_stop": is_web and active_status in ("QUEUED", "RUNNING"),
            "can_resume": is_web and active_status is None and (pending > 0 or failed > 0),
        }

    def active_job(self) -> str | None:
        with self._lock:
            return next(iter(self._active), None)

    def remove_stale_staging(self) -> None:
        """Delete uploads that never finished, left behind by a crash."""

        for folder in self.uploads.glob(f"{_STAGING_PREFIX}job-*"):
            if time.time() - folder.stat().st_mtime > _STALE_STAGING_SECONDS:
                shutil.rmtree(folder, ignore_errors=True)

    def close(self) -> None:
        """Stop at the next image and wait until finished results are saved."""

        with self._lock:
            for job in self._active.values():
                job.stop.set()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def _submit(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._active:
                raise JobConflict("This job is already running.")
            self._errors.pop(job_id, None)
            job = _ActiveJob()
            self._active[job_id] = job
            job.future = self._worker.submit(self._run, job_id, job)

    def _run(self, job_id: str, job: _ActiveJob) -> None:
        completed = False
        try:
            with self._lock:
                if not job.stop.is_set():
                    job.status = "RUNNING"
            details = self._job_details(job_id)
            if details is None:
                raise BatchError("The uploaded files are no longer available.")
            summary = BatchProcessor(
                BatchConfig(
                    input_dir=self.uploads / job_id / "images",
                    output_dir=self.results / job_id,
                    preprocessing_methods=tuple(details["preprocessing_methods"]),
                    recursive=True,
                    resume=True,
                    process_duplicates=details["process_duplicates"],
                ),
                self.config,
                self._engine,
                should_stop=job.stop.is_set,
            ).run()
            completed = summary.run_status is RunStatus.COMPLETED
        except Exception as error:
            logger.exception("Batch job %s failed", job_id)
            with self._lock:
                self._errors[job_id] = str(error)
        finally:
            with self._lock:
                self._active.pop(job_id, None)
        if completed and self._on_completed is not None:
            self._on_completed(job_id)

    def _require_web_job(self, identifier: str) -> None:
        if self._job_details(identifier) is None:
            self.run_folder(identifier)
            raise JobConflict("Runs started on the command line are controlled there.")

    def _job_details(self, identifier: str) -> dict[str, Any] | None:
        if not _IDENTIFIER.fullmatch(identifier):
            raise JobNotFound(f"No job found for {identifier!r}.")
        return _read_json(self.uploads / identifier / JOB_FILE) or None


def _read_json(path: Path) -> dict[str, Any]:
    """Read a small status file, or return nothing if it is absent or mid-change."""

    for _ in range(3):
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            return content if isinstance(content, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            # Windows briefly denies access while a file is being replaced.
            time.sleep(0.02)
    return {}


def _modified(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(
        timespec="seconds"
    )


def _is_locked(folder: Path) -> bool:
    if not (folder / LOCK_FILE).exists():
        return False
    try:
        with _exclusive_lock(folder / LOCK_FILE):
            return False
    except BatchError:
        return True
