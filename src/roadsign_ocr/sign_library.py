"""Browse a dataset of sign-class folders while its text is read in the background.

The dataset is only read. Results share the folder used by ``scan`` for every image,
so work done on the command line and in the web application adds up.
"""

import csv
import io
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from roadsign_ocr.batch import (
    JOURNAL_FILE,
    MANIFEST_FILE,
    BatchProcessor,
    ImageStatus,
    _discover,
    _is_supported,
    _write_atomic,
)
from roadsign_ocr.config import AppConfig, BatchConfig
from roadsign_ocr.image_loader import ImageLoadError, load_image
from roadsign_ocr.jobs import JobConflict, JobNotFound, _read_json
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.signs import METHOD, ClassScan, _excel_safe, has_text, mix_classes
from roadsign_ocr.uploads import jpeg_preview

logger = logging.getLogger(__name__)

_INDEX_SECONDS = 30


@dataclass(frozen=True)
class _Reading:
    """The part of a journal record kept in memory for every image."""

    offset: int
    failed: bool
    has_text: bool
    text: str
    confidence: float | None
    duplicate_of: str | None


class SignLibrary:
    """One dataset: its classes, images, OCR progress, and a person's decisions."""

    def __init__(
        self, dataset: Path, config: AppConfig, engine: PaddleOCREngine, workers: int = 1
    ) -> None:
        self.dataset = Path(dataset).resolve()
        self.config = replace(config, batch_size=100)
        self.results = config.output_dir / "signs_scan_all" / "ocr"
        self.decisions_path = config.project_root / "data" / "sign_classes.json"
        self._engine = engine
        self._workers = workers
        self._first: str | None = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._ticks: deque[float] = deque(maxlen=50)
        self._classes: dict[str, list[str]] = {}
        self._names: set[str] = set()
        self._indexed_at: float | None = None
        self._readings: dict[str, _Reading] = {}
        self._offset = 0

    def overview(self) -> dict[str, Any]:
        with self._lock:
            # Checked first, so a run that ends meanwhile is not shown as unfinished.
            running = self._running()
            self._refresh()
            decisions = self._decisions()
            classes = []
            for folder, names in self._classes.items():
                scan = ClassScan(folder)
                for name in names:
                    reading = self._reading(name)
                    if reading is not None:
                        scan.images += 1
                        scan.failed += reading.failed
                        scan.with_text += reading.has_text
                classes.append(
                    {
                        "name": folder,
                        "images": len(names),
                        "example": names[len(names) // 2] if names else None,
                        "read": scan.images,
                        "with_text": scan.with_text,
                        "failed": scan.failed,
                        "suggestion": scan.suggestion if scan.readable else None,
                        "decision": decisions.get(folder),
                    }
                )
            total = len(self._names)
            done = sum(item["read"] for item in classes)
            if running:
                status = "STOPPING" if self._stop.is_set() else "RUNNING"
            elif total and done == total:
                status = "COMPLETED"
            else:
                status = "INTERRUPTED" if done else "NOT_STARTED"
            ticks = list(self._ticks)
            pace = (ticks[-1] - ticks[0]) / (len(ticks) - 1) if len(ticks) >= 20 else None
            return {
                "dataset": self.dataset.name,
                "dataset_found": self.dataset.is_dir(),
                "status": status,
                "preparing": running and not ticks,
                "error": self._error,
                "images": total,
                "read": done,
                "with_text": sum(item["with_text"] for item in classes),
                "failed": sum(item["failed"] for item in classes),
                "seconds_left": pace * (total - done) if running and pace else None,
                "seconds_per_image": pace if running else None,
                "first": self._first if running else None,
                "workers": self._workers,
                "classes": classes,
            }

    def start(self, first: str | None = None) -> None:
        """Read every image that has no result yet, and retry failed ones.

        ``first`` names a class to read before the others, also during a run.
        """

        with self._lock:
            if first is not None:
                self._refresh()
                if first not in self._classes:
                    raise JobNotFound(f"No class named {first!r}.")
            if self._running():
                if self._stop.is_set():
                    raise JobConflict("OCR is still stopping. Try again in a moment.")
                if first is None:
                    raise JobConflict("OCR is already running.")
                self._first = first
                return
            if not self.dataset.is_dir():
                raise JobConflict("The dataset folder was not found.")
            self._first = first
            self._stop.clear()
            self._ticks.clear()
            self._error = None
            self._thread = threading.Thread(target=self._run, name="signs", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self._running():
                raise JobConflict("OCR is not running.")
            self._stop.set()

    def close(self) -> None:
        """Stop at the next image and wait until finished results are saved."""

        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def images(
        self, folder: str, show: str, search: str, offset: int, limit: int
    ) -> dict[str, Any]:
        """List one class's images, or every class's when ``folder`` is empty."""

        with self._lock:
            self._refresh()
            if folder and folder not in self._classes:
                raise JobNotFound(f"No class named {folder!r}.")
            names = (
                self._classes[folder]
                if folder
                else [name for group in self._classes.values() for name in group]
            )
            words = search.casefold().split()
            found = []
            for name in names:
                reading = self._reading(name)
                if show != "all" and show != _state(reading):
                    continue
                if words:
                    content = f"{name} {reading.text if reading else ''}".casefold()
                    if not all(word in content for word in words):
                        continue
                found.append(name)
            return {
                "total": len(found),
                "items": [self._describe(name) for name in found[offset : offset + limit]],
            }

    def detail(self, name: str) -> dict[str, Any]:
        """Add the text boxes, whose coordinates are in the enlarged image OCR read."""

        with self._lock:
            self._require(name)
            reading = self._reading(name)
            details: dict[str, Any] = {
                **self._describe(name),
                "regions": [],
                "processed_width": None,
                "processed_height": None,
                "error": None,
            }
            if reading is None:
                return details
            with (self.results / JOURNAL_FILE).open("rb") as file:
                file.seek(reading.offset)
                record = json.loads(file.readline())
        result = record["results"][0] if record["results"] else {}
        for key in ("regions", "processed_width", "processed_height"):
            details[key] = result.get(key, details[key])
        details["error"] = record["error"] or result.get("error")
        return details

    def image(self, name: str, size: int) -> bytes:
        """Return a JPEG copy. Only files listed in the dataset can be requested."""

        with self._lock:
            self._require(name)
        try:
            image = load_image(self.dataset / name)
        except (ImageLoadError, OSError) as error:
            raise ValueError("This image could not be opened.") from error
        return jpeg_preview(PaddleOCREngine._prepare_input(image), size)

    def decide(self, folder: str, decision: str | None) -> None:
        """Save a person's decision about a class, or clear it."""

        with self._lock:
            self._refresh()
            if folder not in self._classes:
                raise JobNotFound(f"No class named {folder!r}.")
            decisions = self._decisions()
            decisions.pop(folder, None)
            if decision:
                decisions[folder] = decision
            self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(
                self.decisions_path,
                lambda file: json.dump(decisions, file, ensure_ascii=False, indent=2),
            )

    def export(self, kind: str) -> str:
        """Return a CSV of every class, or of every image that has been read."""

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        if kind == "classes":
            writer.writerow(
                (
                    "class", "final_decision", "suggestion", "images", "images_read",
                    "images_with_text", "failed",
                )
            )
            for item in self.overview()["classes"]:
                writer.writerow(
                    (
                        _excel_safe(item["name"]), item["decision"] or "",
                        item["suggestion"] or "", item["images"], item["read"],
                        item["with_text"], item["failed"],
                    )
                )
            return output.getvalue()
        writer.writerow(("image_name", "class", "result", "ocr_text", "confidence"))
        with self._lock:
            self._refresh()
            for folder, names in self._classes.items():
                for name in names:
                    reading = self._reading(name)
                    if reading is None:
                        continue
                    confidence = reading.confidence
                    writer.writerow(
                        (
                            _excel_safe(name), _excel_safe(folder), _state(reading),
                            _excel_safe(reading.text),
                            "" if confidence is None else round(confidence, 3),
                        )
                    )
        return output.getvalue()

    def _running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        def should_stop() -> bool:
            self._ticks.append(time.monotonic())
            return self._stop.is_set()

        try:
            BatchProcessor(
                BatchConfig(
                    input_dir=self.dataset,
                    output_dir=self.results,
                    preprocessing_methods=(METHOD,),
                    recursive=True,
                    resume=(self.results / MANIFEST_FILE).exists(),
                ),
                self.config,
                self._engine,
                should_stop=should_stop,
                order=mix_classes,
                first=lambda: self._first,
                workers=self._workers,
            ).run()
        except Exception as error:
            logger.exception("Reading the sign dataset failed")
            self._error = str(error)

    def _refresh(self) -> None:
        now = time.monotonic()
        if self._indexed_at is None or now - self._indexed_at > _INDEX_SECONDS:
            classes: dict[str, list[str]] = {}
            if self.dataset.is_dir():
                classes = {
                    name: []
                    for name in sorted(p.name for p in self.dataset.iterdir() if p.is_dir())
                    if not name.startswith(".")
                }
                for name in _discover(self.dataset, recursive=True):
                    if "/" in name and _is_supported(name):
                        classes.setdefault(name.split("/")[0], []).append(name)
            self._classes = classes
            self._names = {name for names in classes.values() for name in names}
            self._indexed_at = time.monotonic()
        self._read_journal()

    def _read_journal(self) -> None:
        """Take in records added since the last call."""

        path = self.results / JOURNAL_FILE
        size = path.stat().st_size if path.exists() else 0
        # Results of another dataset must not be shown for this one.
        ours = _read_json(self.results / MANIFEST_FILE).get("input_dir") == str(self.dataset)
        if size < self._offset or not ours:
            self._readings, self._offset = {}, 0
        if size <= self._offset or not ours:
            return
        with path.open("rb") as file:
            file.seek(self._offset)
            for line in file:
                if not line.endswith(b"\n"):
                    break  # Still being written.
                record = json.loads(line)
                if record["status"] != ImageStatus.UNSUPPORTED.value:
                    result = record["results"][0] if record["results"] else {}
                    failed = record["status"] == ImageStatus.FAILED.value
                    self._readings[record["image_name"]] = _Reading(
                        offset=self._offset,
                        failed=failed,
                        has_text=bool(result) and not failed and has_text(result),
                        text=" ".join(result.get("text", "").split()),
                        confidence=result.get("confidence"),
                        duplicate_of=record["duplicate_of"],
                    )
                self._offset += len(line)

    def _reading(self, name: str) -> _Reading | None:
        """An identical file is not read twice, so it shows its twin's result."""

        reading = self._readings.get(name)
        if reading is not None and reading.duplicate_of:
            return self._readings.get(reading.duplicate_of)
        return reading

    def _describe(self, name: str) -> dict[str, Any]:
        reading = self._reading(name)
        return {
            "name": name,
            "class_name": name.split("/")[0],
            "state": _state(reading),
            "text": reading.text if reading else "",
            "confidence": reading.confidence if reading else None,
        }

    def _require(self, name: str) -> None:
        self._refresh()
        if name not in self._names:
            raise JobNotFound("This image is not in the dataset.")

    def _decisions(self) -> dict[str, str]:
        if not self.decisions_path.exists():
            return {}
        # An unreadable file is an error: treating it as empty would erase earlier work.
        return json.loads(self.decisions_path.read_text(encoding="utf-8"))


def _state(reading: _Reading | None) -> str:
    if reading is None:
        return "pending"
    if reading.failed:
        return "failed"
    return "text" if reading.has_text else "no_text"
