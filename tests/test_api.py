import base64
import io
import json
import os
import tempfile
import threading
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from roadsign_ocr.api import ApiSettings, create_app
from roadsign_ocr.batch import _exclusive_lock
from roadsign_ocr.config import AppConfig
from roadsign_ocr.evaluation import load_ground_truth
from roadsign_ocr.jobs import SharedEngine
from roadsign_ocr.uploads import UploadError, safe_relative_path
from test_batch import BatchTestCase


def png(level: int, width: int = 30, height: int = 20) -> bytes:
    image = np.full((height, width, 3), level, np.uint8)
    return cv2.imencode(".png", image)[1].tobytes()


class ApiTestCase(BatchTestCase):
    """A server with its own project folder and a mocked OCR model."""

    limits: dict[str, int] = {}

    def setUp(self) -> None:
        super().setUp()
        self.config = AppConfig(project_root=self.root)
        self.engine = SharedEngine(paddle_ocr_factory=self.factory)
        app = create_app(
            ApiSettings(
                app=self.config,
                allowed_hosts=("testserver", "localhost"),
                **self.limits,
            ),
            self.engine,
        )
        self.client = TestClient(app, raise_server_exceptions=False)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def start_batch(self, files: dict[str, bytes], **form: object) -> dict:
        response = self.client.post(
            "/api/ocr/batch",
            files=[("files", (Path(name).name, data)) for name, data in files.items()],
            data={"paths": json.dumps(list(files)), **form},
        )
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()

    def wait_for(self, job_id: str, *statuses: str) -> dict:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            job = self.client.get(f"/api/ocr/batch/{job_id}").json()
            if job["status"] in (statuses or ("COMPLETED",)):
                return job
            time.sleep(0.02)
        self.fail(f"Job did not reach {statuses}: {job}")


class HealthAndSecurityTests(ApiTestCase):
    def test_health_does_not_load_the_model(self) -> None:
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertFalse(response.json()["ocr_engine"]["loaded"])
        self.factory.assert_not_called()

    def test_documentation_is_available(self) -> None:
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertIn("/api/health", self.client.get("/openapi.json").json()["paths"])

    def test_cors_allows_only_the_configured_frontend(self) -> None:
        for origin, allowed in (
            ("http://localhost:5173", "http://localhost:5173"),
            ("https://evil.example", None),
        ):
            with self.subTest(origin=origin):
                response = self.client.get("/api/health", headers={"Origin": origin})
                self.assertEqual(
                    response.headers.get("access-control-allow-origin"), allowed
                )

    def test_other_websites_cannot_change_state(self) -> None:
        url = "/api/ocr/single"
        for origin in ("https://evil.example", "null", "http://localhost:9999"):
            with self.subTest(origin=origin):
                response = self.client.post(url, headers={"Origin": origin})
                self.assertEqual(response.status_code, 403)
        for origin in ("http://localhost:5173", "http://testserver"):
            with self.subTest(origin=origin):
                response = self.client.post(url, headers={"Origin": origin})
                self.assertNotEqual(response.status_code, 403)

    def test_unknown_host_names_are_refused(self) -> None:
        response = self.client.get("/api/health", headers={"Host": "evil.example"})

        self.assertEqual(response.status_code, 400)

    def test_settings_come_from_the_environment_and_are_validated(self) -> None:
        settings = ApiSettings.from_environment(
            {
                "ROADSIGN_OCR_MAX_UPLOAD_MB": "5",
                "ROADSIGN_OCR_CORS_ORIGINS": "http://localhost:3000/, http://a.test",
            }
        )

        self.assertEqual(settings.max_upload_mb, 5)
        self.assertEqual(settings.cors_origins, ("http://localhost:3000", "http://a.test"))
        for environment in (
            {"ROADSIGN_OCR_MAX_UPLOAD_MB": "many"},
            {"ROADSIGN_OCR_MAX_UPLOAD_MB": "0"},
            {"ROADSIGN_OCR_CORS_ORIGINS": "*"},
        ):
            with self.subTest(environment=environment), self.assertRaises(ValueError):
                ApiSettings.from_environment(environment)


class SingleImageTests(ApiTestCase):
    limits = {"max_upload_mb": 1, "max_image_megapixels": 1}

    def post(self, name: str, content: bytes, **form: object):
        return self.client.post(
            "/api/ocr/single", files={"file": (name, content)}, data=form
        )

    def test_returns_text_boxes_quality_and_previews(self) -> None:
        before = set(Path(tempfile.gettempdir()).glob("roadsign-ocr-*"))

        response = self.post("sign.png", png(90), preprocessing_method="upscale")

        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["text"], "SIGN 90")
        self.assertEqual(data["preprocessing_method"], "upscale")
        self.assertEqual((data["processed_width"], data["processed_height"]), (60, 40))
        self.assertEqual(data["quality"]["label"], "LOW_RESOLUTION")
        self.assertEqual(data["regions"][0]["confidence"], 0.9)
        self.assertEqual(len(data["regions"][0]["bounding_box"]), 4)
        self.assertGreaterEqual(data["processing_time_seconds"], 0)
        for key, width in (("original_preview", 30), ("processed_preview", 60)):
            content = base64.b64decode(data[key].partition(",")[2])
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image.shape[1], width)
        self.assertEqual(
            set(Path(tempfile.gettempdir()).glob("roadsign-ocr-*")), before
        )
        self.assertFalse((self.root / "data").exists())

    def test_invalid_uploads_are_refused_before_ocr(self) -> None:
        cases = (
            ("wrong type", "notes.txt", b"hello", 415),
            ("renamed file", "fake.png", b"hello", 422),
            ("corrupt", "bad.png", b"\x89PNG\r\n\x1a\nbroken", 422),
            ("empty", "empty.png", b"", 422),
            ("too many bytes", "big.png", b"x" * (1024 * 1024 + 1), 413),
            ("body over limit", "huge.png", b"x" * (3 * 1024 * 1024), 413),
            ("too many pixels", "wide.png", png(1, 2000, 600), 413),
            ("hidden name", ".png", png(1), 422),
        )
        for label, name, content, status in cases:
            with self.subTest(label):
                response = self.post(name, content)
                self.assertEqual(response.status_code, status, response.text)
                self.assertIsInstance(response.json()["detail"], str)
                self.assertNotIn("roadsign-ocr-", response.text)
        self.assertEqual(self.post("a.png", png(1), preprocessing_method="x").status_code, 422)
        self.assertEqual(self.client.post("/api/ocr/single").status_code, 422)
        self.factory.assert_not_called()

    def test_limit_applies_to_streamed_uploads_without_a_length(self) -> None:
        def body():
            yield b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n\r\n"
            for _ in range(40):
                yield b"x" * 100_000

        response = self.client.post(
            "/api/ocr/single",
            content=body(),
            headers={"Content-Type": "multipart/form-data; boundary=x"},
        )

        self.assertEqual(response.status_code, 413, response.text)

    def test_engine_errors_have_clear_statuses_without_internal_details(self) -> None:
        self.model.predict.side_effect = RuntimeError("secret C:/path")
        failed = self.post("a.png", png(1))
        self.assertEqual(failed.status_code, 500)
        self.assertNotIn("secret", failed.text)

    def test_engine_start_failure_is_service_unavailable(self) -> None:
        self.factory.side_effect = RuntimeError("no model")

        self.assertEqual(self.post("a.png", png(1)).status_code, 503)

    def test_unexpected_errors_are_json_without_details(self) -> None:
        with patch("roadsign_ocr.api.load_image", side_effect=RuntimeError("secret")):
            response = self.post("a.png", png(1))

        self.assertEqual(response.status_code, 500)
        self.assertIn("Unexpected server error", response.json()["detail"])


class UploadNameTests(unittest.TestCase):
    def test_paths_cannot_leave_their_folder(self) -> None:
        for name in (
            "../a.png",
            "a/../../b.png",
            "/etc/a.png",
            "C:\\a.png",
            "C:a.png",
            "\\\\server\\share\\a.png",
            "a//b.png",
            "a.png:stream.png",
            "con.png",
            "NUL",
            "folder./a.png",
            " a.png",
            "a\x00.png",
            "",
            "x" * 200 + ".png",
        ):
            with self.subTest(name=name), self.assertRaises(UploadError):
                safe_relative_path(name)
        self.assertEqual(str(safe_relative_path("north\\sign 1.PNG")), "north/sign 1.PNG")
        self.assertEqual(str(safe_relative_path("路标.jpg")), "路标.jpg")


class BatchJobTests(ApiTestCase):
    limits = {"max_batch_files": 6, "max_upload_mb": 1}

    def hold_ocr(self) -> tuple[threading.Semaphore, threading.Semaphore]:
        """Make each OCR call wait, so tests control when images finish."""

        started, allowed = threading.Semaphore(0), threading.Semaphore(0)

        def predict(image: np.ndarray) -> list[dict]:
            started.release()
            self.assertTrue(allowed.acquire(timeout=20))
            return self.predict(image)

        self.model.predict.side_effect = predict
        # Never leave the OCR thread waiting if a test fails.
        self.addCleanup(allowed.release, 100)
        return started, allowed

    def test_job_runs_in_background_and_reports_results(self) -> None:
        job = self.start_batch(
            {
                "a.png": png(1),
                "north/b.png": png(2),
                "copy.png": png(1),
                "bad.png": b"broken",
            },
            preprocessing_methods=["original", "clahe"],
        )
        self.assertIn(job["status"], ("QUEUED", "RUNNING"))

        job = self.wait_for(job["job_id"])

        self.assertEqual((job["completed"], job["failed"], job["duplicates"]), (2, 1, 1))
        self.assertEqual((job["total_files"], job["pending_files"]), (4, 0))
        self.assertEqual(job["percent"], 100)
        self.assertEqual(job["preprocessing_methods"], ["original", "clahe"])
        self.assertEqual((job["can_stop"], job["can_resume"]), (False, True))
        self.factory.assert_called_once()
        results = self.root / "outputs" / "batch-web" / job["job_id"]
        self.assertTrue((results / "results.csv").is_file())
        uploaded = self.root / "data" / "uploads" / job["job_id"] / "images"
        self.assertEqual((uploaded / "north" / "b.png").read_bytes(), png(2))

    def test_stop_and_resume_continue_the_same_batch(self) -> None:
        started, allowed = self.hold_ocr()
        job_id = self.start_batch({f"{i}.png": png(i) for i in range(5)})["job_id"]
        started.acquire()
        allowed.release()
        started.acquire()
        running = self.wait_for(job_id, "RUNNING")
        self.assertEqual((running["completed"], running["pending_files"]), (1, 4))
        self.assertTrue(running["can_stop"])
        self.assertEqual(self.client.get("/api/health").json()["active_job"], job_id)
        self.assertEqual(
            self.client.post(f"/api/ocr/batch/{job_id}/resume").status_code, 409
        )

        stopping = self.client.post(f"/api/ocr/batch/{job_id}/stop")
        self.assertEqual(stopping.status_code, 202)
        self.assertEqual(stopping.json()["status"], "STOPPING")
        allowed.release()
        stopped = self.wait_for(job_id, "INTERRUPTED")

        # The image being read when stop was requested is finished and kept.
        self.assertEqual((stopped["completed"], stopped["pending_files"]), (2, 3))
        self.assertTrue(stopped["can_resume"])
        self.assertEqual(
            self.client.post(f"/api/ocr/batch/{job_id}/stop").status_code, 409
        )

        allowed.release(10)
        resumed = self.client.post(f"/api/ocr/batch/{job_id}/resume")
        self.assertEqual(resumed.status_code, 202)
        finished = self.wait_for(job_id)

        self.assertEqual((finished["completed"], finished["pending_files"]), (5, 0))
        self.assertEqual(self.model.predict.call_count, 5)
        self.factory.assert_called_once()
        journal = self.root / "outputs" / "batch-web" / job_id / "results.jsonl"
        self.assertEqual(len(journal.read_bytes().splitlines()), 5)
        self.assertEqual(
            self.client.post(f"/api/ocr/batch/{job_id}/resume").status_code, 409
        )

    def test_single_image_is_served_while_a_batch_runs(self) -> None:
        started, allowed = self.hold_ocr()
        self.start_batch({f"{i}.png": png(i) for i in range(4)})
        started.acquire()
        with ThreadPoolExecutor(1) as pool:
            single = pool.submit(
                self.client.post, "/api/ocr/single", files={"file": ("s.png", png(99))}
            )
            while self.engine._thread._work_queue.qsize() < 1:
                time.sleep(0.01)
            # The server still answers while both OCR calls are waiting.
            self.assertEqual(self.client.get("/api/health").status_code, 200)
            allowed.release(2)
            self.assertEqual(single.result(timeout=20).json()["text"], "SIGN 99")
        self.factory.assert_called_once()

    def test_second_job_waits_and_can_be_stopped_before_it_starts(self) -> None:
        started, allowed = self.hold_ocr()
        first = self.start_batch({"a.png": png(1)})["job_id"]
        started.acquire()
        second = self.start_batch({"b.png": png(2)})
        self.assertEqual(second["status"], "QUEUED")

        response = self.client.post(f"/api/ocr/batch/{second['job_id']}/stop")

        self.assertEqual(response.json()["status"], "INTERRUPTED")
        allowed.release(5)
        self.wait_for(first)
        self.client.post(f"/api/ocr/batch/{second['job_id']}/resume")
        self.assertEqual(self.wait_for(second["job_id"])["completed"], 1)

    def test_server_shutdown_saves_progress_and_a_new_server_resumes(self) -> None:
        started, allowed = self.hold_ocr()
        job_id = self.start_batch({f"{i}.png": png(i) for i in range(3)})["job_id"]
        started.acquire()
        threading.Timer(0.2, allowed.release).start()

        self.client.__exit__(None, None, None)

        self.model.predict.side_effect = self.predict
        app = create_app(
            ApiSettings(app=self.config, allowed_hosts=("testserver",)),
            SharedEngine(paddle_ocr_factory=self.factory),
        )
        with TestClient(app) as self.client:
            job = self.wait_for(job_id, "INTERRUPTED")
            self.assertEqual((job["completed"], job["pending_files"]), (1, 2))
            self.client.post(f"/api/ocr/batch/{job_id}/resume")
            self.assertEqual(self.wait_for(job_id)["completed"], 3)
            self.client.get("/api/health")
        # The cleanup expects an open client.
        self.client.__enter__()

    def test_job_killed_mid_run_is_shown_as_interrupted(self) -> None:
        job_id = self.start_batch({"a.png": png(1)})["job_id"]
        self.wait_for(job_id)
        folder = self.root / "outputs" / "batch-web" / job_id
        summary = json.loads((folder / "summary.json").read_text("utf-8"))
        summary.update(run_status="RUNNING", pending_files=1)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

        job = self.client.get(f"/api/ocr/batch/{job_id}").json()
        self.assertEqual((job["status"], job["can_resume"]), ("INTERRUPTED", True))
        with _exclusive_lock(folder / "batch.lock"):
            job = self.client.get(f"/api/ocr/batch/{job_id}").json()
            self.assertEqual(job["status"], "RUNNING")

    def test_engine_failure_is_reported_on_the_job(self) -> None:
        self.factory.side_effect = RuntimeError("no model files")

        job = self.wait_for(self.start_batch({"a.png": png(1)})["job_id"], "ABORTED")

        self.assertIn("no model files", job["error"])
        self.assertTrue(job["can_resume"])

    def test_invalid_batches_leave_nothing_behind(self) -> None:
        good = ("files", ("a.png", png(1)))
        cases = (
            ("text file", [good, ("files", ("notes.txt", b"x"))], {}, 415),
            ("traversal", [good], {"paths": '["../../evil.png"]'}, 422),
            ("path count", [good], {"paths": '["a.png", "b.png"]'}, 422),
            ("path json", [good], {"paths": "a.png"}, 422),
            ("same name", [good, ("files", ("A.PNG", png(2)))], {}, 422),
            ("too many", [("files", (f"{i}.png", png(i))) for i in range(7)], {}, 413),
            ("too large", [good, ("files", ("b.png", b"x" * 1048577))], {}, 413),
            ("bad method", [good], {"preprocessing_methods": "magic"}, 422),
            (
                "repeated method",
                [good],
                {"preprocessing_methods": ["clahe", "clahe"]},
                422,
            ),
            ("no files", [], {"paths": "[]"}, 422),
        )
        for label, files, form, status in cases:
            with self.subTest(label):
                response = self.client.post("/api/ocr/batch", files=files, data=form)
                self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(list((self.root / "data").rglob("*.png")), [])
        self.assertEqual(self.client.get("/api/ocr/batch").json(), [])

    def test_unknown_or_unsafe_job_ids_are_not_found(self) -> None:
        for job_id in ("job-missing", "..", "%2e%2e", "..%5C..%5Cdata", "a%2Fb", ".hidden"):
            with self.subTest(job_id=job_id):
                response = self.client.get(f"/api/ocr/batch/{job_id}")
                self.assertEqual(response.status_code, 404)
        for action in ("stop", "resume"):
            response = self.client.post(f"/api/ocr/batch/job-missing/{action}")
            self.assertEqual(response.status_code, 404)

    def test_command_line_runs_are_listed_but_not_controlled(self) -> None:
        self.add_image("a.png", 1)
        self.output = self.root / "outputs" / "batch"
        self.run_batch()
        web = self.start_batch({"b.png": png(2)})["job_id"]
        self.wait_for(web)

        runs = {run["job_id"]: run for run in self.client.get("/api/ocr/batch").json()}

        self.assertEqual(set(runs), {"batch", web})
        self.assertEqual(runs["batch"]["source"], "command_line")
        self.assertFalse(runs["batch"]["can_resume"])
        self.assertEqual(self.client.post("/api/ocr/batch/batch/stop").status_code, 409)


class ResultsTests(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.truth = self.root / "data" / "ground_truth" / "ground_truth.csv"

    def write_truth(self, *rows: str) -> None:
        self.truth.parent.mkdir(parents=True, exist_ok=True)
        self.truth.write_text(
            "\n".join(("image_name,ground_truth_text", *rows)) + "\n", encoding="utf-8"
        )

    def finished_batch(self, files: dict[str, bytes], **form: object) -> str:
        job_id = self.start_batch(files, **form)["job_id"]
        self.wait_for(job_id)
        self.wait_for_report(job_id)
        return job_id

    def wait_for_report(self, report_id: str, status: str = "READY") -> dict:
        deadline = time.monotonic() + 30
        report: dict = {}
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/reports/{report_id}")
            report = response.json()
            if response.status_code == 200 and report["status"] == status:
                return report
            time.sleep(0.05)
        self.fail(f"Report did not become {status}: {report}")

    def get(self, url: str, status: int = 200):
        response = self.client.get(url)
        self.assertEqual(response.status_code, status, response.text)
        return response

    def test_everything_works_before_any_run(self) -> None:
        dashboard = self.get("/api/dashboard").json()
        self.assertEqual((dashboard["runs"], dashboard["processed"]), (0, 0))
        self.assertIsNone(dashboard["average_ocr_seconds"])
        self.assertEqual(dashboard["evaluation"]["status"], "NO_GROUND_TRUTH")
        self.assertEqual(self.get("/api/reports").json(), [])
        self.assertEqual(self.get("/api/review").json()["items"], [])
        self.write_truth("a.png,STOP")
        evaluation = self.get("/api/evaluation/summary").json()
        self.assertEqual(evaluation["status"], "NOT_CALCULATED")
        self.assertIn("No batch", evaluation["message"])

    def test_dashboard_counts_each_outcome_once(self) -> None:
        def predict(image: np.ndarray) -> list[dict]:
            return [] if image[0, 0, 0] == 7 else self.predict(image)

        self.model.predict.side_effect = predict
        self.finished_batch(
            {"a.png": png(1), "copy.png": png(1), "blank.png": png(7), "bad.png": b"x"},
            preprocessing_methods=["original", "grayscale"],
        )

        data = self.get("/api/dashboard").json()

        expected = {
            "runs": 1,
            "processed": 3,
            "successful": 1,
            "failed": 1,
            "unreadable": 1,
            "duplicates": 1,
            "manual_review": 2,
        }
        self.assertEqual({key: data[key] for key in expected}, expected)
        self.assertEqual(data["quality_counts"], {"LOW_RESOLUTION": 2})
        self.assertGreaterEqual(data["average_ocr_seconds"], 0)

    def test_no_accuracy_without_ground_truth(self) -> None:
        job_id = self.finished_batch({"a.png": png(1)})

        evaluation = self.get("/api/evaluation/summary").json()
        self.assertEqual(evaluation["status"], "NO_GROUND_TRUTH")
        self.assertNotIn("by_method", evaluation)
        report = self.get(f"/api/reports/{job_id}").json()
        self.assertEqual(report["accuracy_status"], "NOT_CALCULATED")
        self.assertNotIn("by_method", report["content"]["accuracy"])

        self.write_truth("other.png,STOP")
        self.assertEqual(
            self.get("/api/evaluation/summary").json()["status"], "NOT_CALCULATED"
        )
        self.truth.write_text("wrong header\n", encoding="utf-8")
        invalid = self.get("/api/evaluation/summary").json()
        self.assertEqual(invalid["status"], "INVALID_GROUND_TRUTH")

    def test_accuracy_is_calculated_from_ground_truth(self) -> None:
        self.write_truth("a.png,SIGN 1", "b.png,SIGN 9")
        job_id = self.finished_batch({"a.png": png(1), "b.png": png(2)})

        evaluation = self.get(f"/api/evaluation/summary?batch_id={job_id}").json()

        self.assertEqual(evaluation["status"], "CALCULATED")
        metrics = evaluation["by_method"][0]["metrics"]
        self.assertEqual((metrics["cer"], metrics["exact_match_accuracy"]), (1 / 12, 0.5))
        report = self.get(f"/api/reports/{job_id}").json()
        self.assertEqual(
            report["content"]["accuracy"]["by_method"], evaluation["by_method"]
        )
        self.get("/api/evaluation/summary?batch_id=missing", 404)

    def test_report_downloads_and_images(self) -> None:
        job_id = self.finished_batch(
            {"a.png": png(1)}, preprocessing_methods=["original", "clahe"]
        )
        (listed,) = self.get("/api/reports").json()
        self.assertEqual((listed["report_id"], listed["outdated"]), (job_id, False))

        folder = self.root / "outputs" / "reports" / job_id
        for kind, name in (
            ("csv", "summary.csv"),
            ("json", "report.json"),
            ("markdown", "report.md"),
            ("review", "review.csv"),
        ):
            with self.subTest(kind=kind):
                response = self.get(f"/api/reports/{job_id}/download?format={kind}")
                self.assertEqual(response.content, (folder / name).read_bytes())
                self.assertIn(
                    f'filename="{job_id}-{name}"', response.headers["content-disposition"]
                )
        archive = self.get(f"/api/reports/{job_id}/download?format=zip")
        with zipfile.ZipFile(io.BytesIO(archive.content)) as content:
            self.assertIsNone(content.testzip())
            self.assertEqual(
                sorted(content.namelist()), sorted(self.report_files(job_id))
            )
        self.assertEqual(list(Path(tempfile.gettempdir()).glob("roadsign-ocr-*.zip")), [])
        self.get(f"/api/reports/{job_id}/download?format=exe", 422)

        for name in self.report_files(job_id):
            if name.endswith(".png"):
                response = self.get(f"/api/reports/{job_id}/files/{name}")
                self.assertEqual(response.headers["content-type"], "image/png")

    def report_files(self, job_id: str) -> list[str]:
        return self.get(f"/api/reports/{job_id}").json()["content"]["files"]

    def test_report_files_cannot_reach_other_files(self) -> None:
        job_id = self.finished_batch({"a.png": png(1)})
        secret = self.root / "outputs" / "reports" / "secret.png"
        secret.write_bytes(png(1))
        listing = self.root / "outputs" / "reports" / job_id / "report.json"
        content = json.loads(listing.read_text("utf-8"))
        content["files"].append("../secret.png")
        listing.write_text(json.dumps(content), encoding="utf-8")

        for name in ("..%2Fsecret.png", "%2E%2E/secret.png", "..%5Csecret.png", "x.png", "report.json"):
            with self.subTest(name=name):
                self.get(f"/api/reports/{job_id}/files/{name}", 404)
        for report_id in ("missing", "..", "%2e%2e", "..%5C..%5Cdata"):
            with self.subTest(report_id=report_id):
                self.get(f"/api/reports/{report_id}", 404)
                self.get(f"/api/reports/{report_id}/download?format=csv", 404)
        self.get(f"/api/reports/{job_id}/download?format=zip", 404)

    def test_existing_report_is_replaced_only_when_confirmed(self) -> None:
        job_id = self.finished_batch({"a.png": png(1)})
        path = self.root / "outputs" / "reports" / job_id / "report.json"
        before = path.stat().st_mtime_ns
        self.write_truth("a.png,SIGN 1")
        # A copied file keeps its old modified time on Windows.
        os.utime(self.truth, (time.time() - 9999, time.time() - 9999))
        self.assertTrue(self.get(f"/api/reports/{job_id}").json()["outdated"])

        refused = self.client.post("/api/reports", json={"batch_id": job_id})
        self.assertEqual(refused.status_code, 409)
        self.assertEqual(path.stat().st_mtime_ns, before)

        accepted = self.client.post(
            "/api/reports", json={"batch_id": job_id, "overwrite": True}
        )
        self.assertEqual(accepted.status_code, 202)
        report = self.wait_for_report(job_id)
        self.assertEqual(report["accuracy_status"], "CALCULATED")
        self.assertFalse(report["outdated"])
        missing = self.client.post("/api/reports", json={"batch_id": "missing"})
        self.assertEqual(missing.status_code, 404)

    def test_failed_report_is_shown_with_its_reason(self) -> None:
        self.truth.parent.mkdir(parents=True)
        self.truth.write_text("wrong header\n", encoding="utf-8")
        job_id = self.start_batch({"a.png": png(1)})["job_id"]

        report = self.wait_for_report(job_id, "FAILED")

        self.assertIn("header", report["error"])
        self.assertIsNone(report["content"])

    def test_review_lists_flagged_images_and_serves_them(self) -> None:
        def predict(image: np.ndarray) -> list[dict]:
            result = self.predict(image)
            if image[0, 0, 0] == 5:
                result[0]["rec_scores"] = [0.4]
            return result

        self.model.predict.side_effect = predict
        job_id = self.finished_batch(
            {"north/weak.png": png(5, 400, 300), "fine.png": png(1)},
            preprocessing_methods=["original", "upscale"],
        )

        review = self.get("/api/review").json()

        self.assertEqual((review["batch_id"], review["total"]), (job_id, 1))
        (item,) = review["items"]
        self.assertEqual(item["image_name"], "north/weak.png")
        self.assertIn("original: lowest confidence 0.40", item["reasons"])
        self.assertEqual(item["results"][0]["regions"][0]["text"], "SIGN 5")
        self.assertIsNone(item["correction"])
        for method in ("original", "upscale"):
            image = self.get(
                f"/api/ocr/batch/{job_id}/image?name=north/weak.png&method={method}"
            )
            self.assertEqual(image.headers["content-type"], "image/jpeg")
            self.assertTrue(image.content.startswith(b"\xff\xd8"))

    def test_images_are_served_only_from_the_run_and_the_data_folder(self) -> None:
        job_id = self.finished_batch({"a.png": png(1)})
        for name in ("../job.json", "missing.png", "C:/Windows/win.ini"):
            with self.subTest(name=name):
                self.get(f"/api/ocr/batch/{job_id}/image?name={name}", 404)
        original = self.root / "data" / "uploads" / job_id / "images" / "a.png"
        original.write_bytes(png(2))
        self.get(f"/api/ocr/batch/{job_id}/image?name=a.png", 409)
        original.unlink()
        self.get(f"/api/ocr/batch/{job_id}/image?name=a.png", 404)

        # A command-line run may read a folder outside the project.
        self.add_image("private.png", 3)
        self.output = self.root / "outputs" / "batch"
        self.run_batch()
        self.get("/api/ocr/batch/batch/image?name=private.png", 403)

    def test_corrections_are_saved_separately_from_ground_truth(self) -> None:
        self.write_truth("a.png,SIGN 9")
        truth = self.truth.read_bytes()
        job_id = self.finished_batch({"a.png": png(1)})
        url = f"/api/review/{job_id}/corrections"
        self.get(f"{url}/export", 404)

        for text in ("first", ' SIGN, "1" '):
            response = self.client.put(url, json={"image_name": "a.png", "text": text})
            self.assertEqual(response.status_code, 200, response.text)

        review = self.get("/api/review").json()
        self.assertEqual(review["corrected"], 1)
        self.assertEqual(review["items"][0]["correction"]["text"], 'SIGN, "1"')
        exported = self.root / "export.csv"
        exported.write_bytes(self.get(f"{url}/export").content)
        self.assertEqual(
            dict(load_ground_truth(exported).entries), {"a.png": 'SIGN, "1"'}
        )
        self.assertEqual(self.truth.read_bytes(), truth)
        for body, status in (
            ({"image_name": "a.png", "text": "  "}, 422),
            ({"image_name": "a.png", "text": ""}, 422),
            ({"image_name": "a.png", "text": "x" * 2001}, 422),
            ({"image_name": "other.png", "text": "x"}, 404),
        ):
            with self.subTest(body=str(body)[:40]):
                self.assertEqual(self.client.put(url, json=body).status_code, status)

    def test_responses_do_not_reveal_local_folders(self) -> None:
        job_id = self.finished_batch({"bad.png": b"broken", "a.png": png(1)})

        for url in (
            "/api/dashboard",
            "/api/ocr/batch",
            f"/api/ocr/batch/{job_id}",
            f"/api/reports/{job_id}",
            "/api/review",
            "/api/evaluation/summary",
        ):
            with self.subTest(url=url):
                self.assertNotIn(self.root.name, self.get(url).text)

    def test_damaged_run_does_not_break_the_dashboard(self) -> None:
        job_id = self.finished_batch({"a.png": png(1)})
        journal = self.root / "outputs" / "batch-web" / job_id / "results.jsonl"
        journal.write_bytes(b"garbage\n" + journal.read_bytes())

        self.assertEqual(
            self.get("/api/dashboard").json()["unreadable_runs"], [job_id]
        )
        self.get(f"/api/review?batch_id={job_id}", 409)

    def test_production_frontend_is_served_when_built(self) -> None:
        dist = self.root / "frontend" / "dist"
        dist.mkdir(parents=True)
        (dist / "index.html").write_text("<title>RoadSign</title>", encoding="utf-8")
        app = create_app(
            ApiSettings(app=self.config, allowed_hosts=("testserver",)), self.engine
        )

        client = TestClient(app)

        self.assertIn("RoadSign", client.get("/").text)
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/api/unknown").status_code, 404)


class SharedEngineTests(BatchTestCase):
    def test_concurrent_calls_use_one_model_on_one_thread(self) -> None:
        threads: set[int] = set()

        def factory(**kwargs: object) -> object:
            threads.add(threading.get_ident())
            return self.model

        def predict(image: np.ndarray) -> list[dict]:
            threads.add(threading.get_ident())
            return self.predict(image)

        self.factory.side_effect = factory
        self.model.predict.side_effect = predict
        engine = SharedEngine(paddle_ocr_factory=self.factory)
        self.addCleanup(engine.close)
        images = [np.full((20, 30, 3), level, np.uint8) for level in range(12)]

        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(engine.process, images))

        self.factory.assert_called_once()
        self.assertEqual(len(threads), 1)
        self.assertNotIn(threading.get_ident(), threads)
        self.assertEqual(
            [result.extracted_text for result in results],
            [f"SIGN {level}" for level in range(12)],
        )


if __name__ == "__main__":
    unittest.main()
