"""Local REST API: ``uvicorn roadsign_ocr.api:app --app-dir src``.

Endpoints are plain functions, which FastAPI runs in worker threads, and every OCR
call runs on the one thread owned by ``SharedEngine``. The event loop is never
blocked by image work.
"""

import base64
import json
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from roadsign_ocr.batch import BatchError, _package_version, default_workers
from roadsign_ocr.config import AppConfig
from roadsign_ocr.image_loader import ImageLoadError, load_image
from roadsign_ocr.jobs import JobConflict, JobManager, JobNotFound, SharedEngine
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.preprocessing import (
    PreprocessingError,
    PreprocessingMethod,
    Preprocessor,
)
from roadsign_ocr.quality_analyzer import QualityAnalyzer
from roadsign_ocr.reporting import ReportError
from roadsign_ocr.sign_library import SignLibrary
from roadsign_ocr.signs import LANGUAGES
from roadsign_ocr.uploads import (
    UploadError,
    jpeg_preview,
    safe_relative_path,
    save_upload,
)
from roadsign_ocr.web_results import DOWNLOADS, ReportManager, RunResults, hide_paths

logger = logging.getLogger(__name__)

_MEGABYTE = 1024 * 1024


@dataclass(frozen=True)
class ApiSettings:
    """Server limits and locations.

    File access stays inside the project, apart from reading ``sign_dataset``. Only
    the person starting the server can choose that folder; the browser cannot.
    """

    app: AppConfig = field(default_factory=AppConfig)
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1")
    max_upload_mb: int = 20
    max_batch_upload_mb: int = 500
    max_batch_files: int = 500
    max_image_megapixels: int = 50
    sign_dataset: Path | None = None
    sign_workers: int = 1

    def __post_init__(self) -> None:
        limits = (
            self.max_upload_mb,
            self.max_batch_upload_mb,
            self.max_batch_files,
            self.max_image_megapixels,
            self.sign_workers,
        )
        if min(limits) < 1:
            raise ValueError("Limits must be at least one.")
        if "*" in self.cors_origins:
            raise ValueError("CORS origins must be listed explicitly.")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] = os.environ) -> "ApiSettings":
        """Read optional ``ROADSIGN_OCR_*`` variables."""

        values: dict[str, Any] = {"sign_workers": default_workers()}
        for name in (
            "max_upload_mb",
            "max_batch_upload_mb",
            "max_batch_files",
            "max_image_megapixels",
            "sign_workers",
        ):
            variable = f"ROADSIGN_OCR_{name.upper()}"
            if text := environment.get(variable, "").strip():
                try:
                    values[name] = int(text)
                except ValueError as error:
                    raise ValueError(f"{variable} must be a whole number.") from error
        if origins := environment.get("ROADSIGN_OCR_CORS_ORIGINS", "").strip():
            values["cors_origins"] = tuple(
                origin.strip().rstrip("/") for origin in origins.split(",") if origin.strip()
            )
        if dataset := environment.get("ROADSIGN_OCR_DATASET", "").strip():
            values["sign_dataset"] = Path(dataset)
        return cls(**values)


class ReportRequest(BaseModel):
    batch_id: str
    overwrite: bool = Field(False, description="Replace this batch's existing report")


class CorrectionRequest(BaseModel):
    image_name: str
    text: str = Field(min_length=1, max_length=2000)


class ClassDecisionRequest(BaseModel):
    class_name: str
    decision: Literal["OCR", "NO OCR"] | None


class _RequestGuard:
    """Reject oversized bodies and state changes requested by other websites.

    CORS only stops other sites reading responses; browsers still send their form
    posts. This API has no login, so those must be refused by origin.
    """

    def __init__(self, app: ASGIApp, settings: ApiSettings) -> None:
        self.app = app
        self.origins = settings.cors_origins
        # Leaves room for multipart headers and form fields.
        self.limits = {
            "/api/ocr/single": (settings.max_upload_mb + 1) * _MEGABYTE,
            "/api/ocr/batch": (settings.max_batch_upload_mb + 5) * _MEGABYTE,
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode("latin-1"): value.decode("latin-1") for key, value in scope["headers"]}
        if scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            origin = headers.get("origin")
            same_server = origin and urlsplit(origin).netloc == headers.get("host")
            if origin and not same_server and origin not in self.origins:
                await _error(403, "Requests from this website are not allowed.")(
                    scope, receive, send
                )
                return

        limit = self.limits.get(scope["path"].rstrip("/"), _MEGABYTE)
        message = f"The request is larger than the {limit // _MEGABYTE} MB limit."
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > limit:
            await _error(413, message)(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            event = await receive()
            received += len(event.get("body", b""))
            if received > limit:
                raise HTTPException(413, message)
            return event

        await self.app(scope, limited_receive, send)


def create_app(
    settings: ApiSettings | None = None, engine: SharedEngine | None = None
) -> FastAPI:
    """Build the application. Nothing is loaded or written until it is needed."""

    settings = settings or ApiSettings.from_environment()
    if settings.sign_dataset is not None:
        # One model for the whole application, which also reads English.
        settings = replace(
            settings, app=replace(settings.app, ocr=LANGUAGES["hindi-marathi"])
        )
    engine = engine or SharedEngine(settings.app.ocr)
    signs = (
        SignLibrary(settings.sign_dataset, settings.app, engine, settings.sign_workers)
        if settings.sign_dataset is not None
        else None
    )
    jobs = JobManager(
        settings.app, engine, on_completed=lambda job_id: reports.build_if_missing(job_id)
    )
    results = RunResults(settings.app, jobs)
    reports = ReportManager(settings.app, jobs, results)
    root = str(settings.app.project_root)
    # Keeps at most one full-size uploaded image decoded at a time.
    single_image = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        jobs.remove_stale_staging()
        yield
        if signs is not None:
            signs.close()
        jobs.close()
        reports.close()
        engine.close()

    app = FastAPI(
        title="RoadSign-OCR API",
        description="Local road-sign OCR. Confidence is the engine's own score, "
        "not accuracy; accuracy needs manually verified ground truth.",
        version="1.0.0",
        lifespan=lifespan,
    )
    # The last one added runs first, so errors from the guard also get CORS headers.
    app.add_middleware(_RequestGuard, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Content-Type"],
    )
    # Stops other sites reaching this server through a DNS name they control.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, error: Exception) -> JSONResponse:
        logger.error("Unexpected API error", exc_info=error)
        return _error(500, "Unexpected server error. See the server log for details.")

    @app.exception_handler(JobNotFound)
    async def not_found(_: Request, error: JobNotFound) -> JSONResponse:
        return _error(404, str(error))

    @app.exception_handler(JobConflict)
    async def conflict(_: Request, error: JobConflict) -> JSONResponse:
        return _error(409, str(error))

    @app.exception_handler(BatchError)
    @app.exception_handler(ReportError)
    async def unusable_results(_: Request, error: RuntimeError) -> JSONResponse:
        return _error(409, hide_paths(str(error), root))

    @app.exception_handler(UploadError)
    async def refused_upload(_: Request, error: UploadError) -> JSONResponse:
        return _error(error.status, str(error))

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, Any]:
        """Report readiness without loading the OCR model."""

        return {
            "status": "ok",
            "ocr_engine": {
                "loaded": engine.initialization_time is not None,
                "device": settings.app.ocr.device,
                "initialization_seconds": engine.initialization_time,
                "paddleocr_version": _package_version("paddleocr"),
                "paddlepaddle_version": _package_version("paddlepaddle"),
            },
            "active_job": jobs.active_job(),
            "preprocessing_methods": [method.value for method in PreprocessingMethod],
            "limits": {
                "max_upload_mb": settings.max_upload_mb,
                "max_batch_upload_mb": settings.max_batch_upload_mb,
                "max_batch_files": settings.max_batch_files,
                "max_image_megapixels": settings.max_image_megapixels,
            },
        }

    @app.post("/api/ocr/single", tags=["ocr"])
    def ocr_single(
        file: Annotated[UploadFile, File(description="One image")],
        preprocessing_method: Annotated[
            PreprocessingMethod, Form()
        ] = PreprocessingMethod.ORIGINAL,
    ) -> dict[str, Any]:
        """Read one image. The upload is deleted as soon as this request ends."""

        name = safe_relative_path(Path(file.filename or "").name).name
        with tempfile.TemporaryDirectory(prefix="roadsign-ocr-") as folder, single_image:
            path = Path(folder) / f"upload{Path(name).suffix.lower()}"
            save_upload(
                file.file, path, name, settings.max_upload_mb, settings.max_image_megapixels
            )
            try:
                image = load_image(path)
            except ImageLoadError as error:
                # The message would otherwise reveal the temporary path.
                raise UploadError(422, str(error).replace(str(path), name)) from error
        return _read_image(image, name, preprocessing_method.value)

    def _read_image(image: Any, name: str, method: str) -> dict[str, Any]:
        config = settings.app
        quality = QualityAnalyzer(config.quality_thresholds).analyze(image)
        try:
            variant = Preprocessor(config.preprocessing).apply(image, method)
        except PreprocessingError as error:
            raise HTTPException(422, f"Preprocessing failed: {error}") from error
        result = engine.process(variant, name, method)
        if result.error_info:
            logger.error("OCR failed for an uploaded image: %s", result.error_info)
            if engine.initialization_time is None:
                raise HTTPException(
                    503, "The OCR engine could not start. See the server log for details."
                )
            raise HTTPException(500, "OCR failed on this image. See the server log.")
        to_display = PaddleOCREngine._prepare_input
        return {
            "image_name": name,
            "preprocessing_method": method,
            "quality": {
                "label": quality.image_quality.value,
                "issues": quality.issues,
                "width": quality.width,
                "height": quality.height,
                "brightness": quality.brightness,
                "contrast": quality.contrast,
                "blur_score": quality.blur_score,
            },
            "text": result.extracted_text,
            "confidence": result.confidence,
            "regions": [asdict(region) for region in result.regions],
            "processed_width": variant.shape[1],
            "processed_height": variant.shape[0],
            "processing_time_seconds": result.processing_time,
            "original_preview": _data_url(jpeg_preview(to_display(image))),
            "processed_preview": _data_url(jpeg_preview(to_display(variant))),
        }

    @app.post("/api/ocr/batch", status_code=202, tags=["batch"])
    def start_batch(
        files: Annotated[list[UploadFile], File(description="Images to read")],
        paths: Annotated[
            str | None,
            Form(description="JSON list of relative paths, in the same order as files"),
        ] = None,
        preprocessing_methods: Annotated[
            list[PreprocessingMethod] | None, Form()
        ] = None,
        process_duplicates: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        """Store copies of the images and start reading them in the background."""

        methods = [
            method.value for method in preprocessing_methods or [PreprocessingMethod.ORIGINAL]
        ]
        if len(set(methods)) != len(methods):
            raise HTTPException(422, "Preprocessing methods must not repeat.")
        if len(files) > settings.max_batch_files:
            raise HTTPException(
                413, f"Upload at most {settings.max_batch_files} files at a time."
            )
        targets = [safe_relative_path(name) for name in _upload_names(files, paths)]
        if len({str(target).casefold() for target in targets}) != len(targets):
            raise HTTPException(422, "Two files have the same name. Rename one of them.")

        staging = jobs.new_staging_folder()
        try:
            for upload, target in zip(files, targets):
                destination = staging / "images" / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                save_upload(
                    upload.file,
                    destination,
                    str(target),
                    settings.max_upload_mb,
                    settings.max_image_megapixels,
                )
            job_id = jobs.create(staging, methods, process_duplicates, len(files))
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return jobs.describe(job_id)

    @app.get("/api/ocr/batch", tags=["batch"])
    def list_batches() -> list[dict[str, Any]]:
        """List web jobs and command-line runs, newest first."""

        return hide_paths(jobs.list_runs(), root)

    @app.get("/api/ocr/batch/{job_id}", tags=["batch"])
    def batch_status(job_id: str) -> dict[str, Any]:
        return hide_paths(jobs.describe(job_id), root)

    @app.get("/api/ocr/batch/{job_id}/image", tags=["batch"], response_class=Response)
    def batch_image(
        job_id: str,
        name: str,
        method: PreprocessingMethod = PreprocessingMethod.ORIGINAL,
    ) -> Response:
        """Return a JPEG preview of an image in a run, as OCR saw it."""

        try:
            with single_image:
                content = results.image(job_id, name, method.value)
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, "This image could not be opened.") from error
        return Response(
            content, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"}
        )

    @app.post("/api/ocr/batch/{job_id}/stop", status_code=202, tags=["batch"])
    def stop_batch(job_id: str) -> dict[str, Any]:
        """Stop after the current image. Finished results are kept."""

        jobs.stop(job_id)
        return jobs.describe(job_id)

    @app.post("/api/ocr/batch/{job_id}/resume", status_code=202, tags=["batch"])
    def resume_batch(job_id: str) -> dict[str, Any]:
        """Continue an unfinished job, and try its failed images again."""

        jobs.resume(job_id)
        return jobs.describe(job_id)

    @app.get("/api/dashboard", tags=["results"])
    def dashboard() -> dict[str, Any]:
        """Totals over every run on this computer."""

        return hide_paths(results.dashboard(), root)

    @app.get("/api/evaluation/summary", tags=["results"])
    def evaluation_summary(batch_id: str | None = None) -> dict[str, Any]:
        """Accuracy for one run, the newest by default, if there is ground truth."""

        return hide_paths(results.evaluation(batch_id), root)

    @app.get("/api/reports", tags=["reports"])
    def list_reports() -> list[dict[str, Any]]:
        return hide_paths(reports.list_reports(), root)

    @app.post("/api/reports", status_code=202, tags=["reports"])
    def build_report(request: ReportRequest) -> dict[str, Any]:
        """Build a report in the background. An existing one needs ``overwrite``."""

        return reports.build(request.batch_id, request.overwrite)

    @app.get("/api/reports/{report_id}", tags=["reports"])
    def report(report_id: str) -> dict[str, Any]:
        return hide_paths(reports.content(report_id), root)

    @app.get("/api/reports/{report_id}/download", tags=["reports"])
    def download_report(
        report_id: str,
        format: Annotated[
            str, Query(pattern="^(csv|json|markdown|review|zip)$")
        ] = "markdown",
    ) -> FileResponse:
        """Download one report file, or everything including images as a ZIP."""

        if format != "zip":
            path = reports.file(report_id, DOWNLOADS[format])
            return FileResponse(path, filename=f"{report_id}-{path.name}")
        handle, name = tempfile.mkstemp(prefix="roadsign-ocr-", suffix=".zip")
        os.close(handle)
        archive = Path(name)
        try:
            reports.write_zip(report_id, archive)
        except BaseException:
            archive.unlink(missing_ok=True)
            raise
        return FileResponse(
            archive,
            filename=f"{report_id}.zip",
            background=BackgroundTask(archive.unlink, missing_ok=True),
        )

    @app.get("/api/reports/{report_id}/files/{name:path}", tags=["reports"])
    def report_image(report_id: str, name: str) -> FileResponse:
        """Return a chart or annotated image that the report lists."""

        if not name.endswith(".png"):
            raise HTTPException(404, "Only report images are available here.")
        return FileResponse(reports.file(report_id, name))

    @app.get("/api/review", tags=["review"])
    def review(
        batch_id: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
    ) -> dict[str, Any]:
        """List images that a person should check, for the newest run by default."""

        return hide_paths(results.review(batch_id, offset, limit), root)

    @app.put("/api/review/{batch_id}/corrections", tags=["review"])
    def save_correction(batch_id: str, request: CorrectionRequest) -> dict[str, Any]:
        """Save a person's reading of an image. Ground-truth files are not changed."""

        text = request.text.strip()
        if not text:
            raise HTTPException(422, "Enter the text shown on the sign.")
        return results.save_correction(batch_id, request.image_name, text)

    @app.get("/api/review/{batch_id}/corrections/export", tags=["review"])
    def export_corrections(batch_id: str) -> Response:
        """Download corrections as CSV, in the ground-truth format."""

        return Response(
            results.corrections_csv(batch_id).encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{batch_id}-corrections.csv"'
            },
        )

    def sign_library() -> SignLibrary:
        if signs is None:
            raise HTTPException(404, "No sign dataset is configured on this server.")
        return signs

    @app.get("/api/signs", tags=["signs"])
    def signs_overview() -> dict[str, Any]:
        """Describe every class folder and the OCR progress."""

        if signs is None:
            return {"configured": False}
        return {"configured": True, **signs.overview()}

    @app.post("/api/signs/start", status_code=202, tags=["signs"])
    def start_signs(class_name: str | None = None) -> dict[str, Any]:
        """Read all remaining images in the background, ``class_name`` first."""

        sign_library().start(class_name)
        return signs_overview()

    @app.post("/api/signs/stop", status_code=202, tags=["signs"])
    def stop_signs() -> dict[str, Any]:
        sign_library().stop()
        return signs_overview()

    @app.put("/api/signs/decision", tags=["signs"])
    def decide_class(request: ClassDecisionRequest) -> dict[str, Any]:
        """Save whether a person decided that a class needs OCR."""

        sign_library().decide(request.class_name, request.decision)
        return signs_overview()

    @app.get("/api/signs/images", tags=["signs"])
    def sign_images(
        class_name: str = "",
        show: Literal["all", "text", "no_text", "pending", "failed"] = "all",
        search: Annotated[str, Query(max_length=100)] = "",
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 60,
    ) -> dict[str, Any]:
        return sign_library().images(class_name, show, search, offset, limit)

    @app.get("/api/signs/detail", tags=["signs"])
    def sign_detail(name: str) -> dict[str, Any]:
        return sign_library().detail(name)

    @app.get("/api/signs/image", tags=["signs"], response_class=Response)
    def sign_image(
        name: str, size: Annotated[int, Query(ge=64, le=1600)] = 320
    ) -> Response:
        library = sign_library()
        try:
            with single_image:
                content = library.image(name, size)
        except ValueError as error:
            raise HTTPException(422, "This image could not be opened.") from error
        return Response(
            content, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"}
        )

    @app.get("/api/signs/export", tags=["signs"])
    def export_signs(kind: Literal["classes", "images"] = "classes") -> Response:
        return Response(
            sign_library().export(kind).encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="sign-{kind}.csv"'},
        )

    website = settings.app.project_root / "frontend" / "dist"
    if website.is_dir():
        # Serves a production build from the same address as the API.
        app.mount("/", StaticFiles(directory=website, html=True), name="frontend")
    return app


def _upload_names(files: list[UploadFile], paths: str | None) -> list[str]:
    if paths is None:
        return [Path(file.filename or "").name for file in files]
    try:
        names = json.loads(paths)
    except ValueError as error:
        raise HTTPException(422, "'paths' must be a JSON list of names.") from error
    if (
        not isinstance(names, list)
        or len(names) != len(files)
        or not all(isinstance(name, str) for name in names)
    ):
        raise HTTPException(422, "'paths' must list one name for each file.")
    return names


def _data_url(content: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(content).decode("ascii")


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status)


app = create_app()
