import csv
import io
import json
import threading
import time
import unittest

from fastapi.testclient import TestClient

from roadsign_ocr.api import ApiSettings, create_app
from roadsign_ocr.batch import BatchProcessor
from roadsign_ocr.config import AppConfig, BatchConfig
from roadsign_ocr.jobs import SharedEngine
from roadsign_ocr.signs import mix_classes
from test_batch import BatchTestCase


class SignLibraryTests(BatchTestCase):
    def setUp(self) -> None:
        super().setUp()
        for number in range(3):
            self.add_image(f"direction_board/{number}.png", 100 + number)
            self.add_image(f"u_turn/{number}.png", 200 + number)
        self.add_image("u_turn/copy.png", 200)
        (self.input / "empty").mkdir()
        (self.input / "direction_board" / "broken.png").write_bytes(b"broken")
        (self.input / "direction_board" / "notes.txt").write_text("x")
        self.model.predict.side_effect = self.read
        self.client = self.connect()

    def read(self, image):
        result = self.predict(image)
        if image[0, 0, 0] >= 200:
            result[0]["rec_texts"] = [""]
        return result

    def connect(self) -> TestClient:
        client = TestClient(
            create_app(
                ApiSettings(
                    app=AppConfig(project_root=self.root),
                    allowed_hosts=("testserver",),
                    sign_dataset=self.input,
                ),
                SharedEngine(paddle_ocr_factory=self.factory),
            ),
            raise_server_exceptions=False,
        )
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def wait(self, *statuses: str) -> dict:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            data = self.client.get("/api/signs").json()
            if data["status"] in statuses:
                return data
            time.sleep(0.02)
        self.fail(data)

    def finish(self) -> dict:
        self.assertEqual(self.client.post("/api/signs/start").status_code, 202)
        return self.wait("COMPLETED")

    def files(self) -> dict:
        return {p: p.read_bytes() for p in self.input.rglob("*") if p.is_file()}

    def test_all_images_are_listed_before_ocr(self) -> None:
        data = self.client.get("/api/signs").json()
        self.assertEqual(
            (data["status"], data["images"], data["read"]), ("NOT_STARTED", 8, 0)
        )
        self.assertEqual(
            [item["name"] for item in data["classes"]],
            ["direction_board", "empty", "u_turn"],
        )
        self.assertIsNone(data["classes"][0]["suggestion"])
        page = self.client.get(
            "/api/signs/images", params={"limit": 3, "offset": 6}
        ).json()
        self.assertEqual((page["total"], len(page["items"])), (8, 2))
        self.factory.assert_not_called()

    def test_reads_every_image_and_keeps_originals(self) -> None:
        before = self.files()
        data = self.finish()
        self.assertEqual((data["read"], data["failed"], data["with_text"]), (8, 1, 3))
        classes = {item["name"]: item for item in data["classes"]}
        self.assertEqual(classes["direction_board"]["suggestion"], "OCR")
        self.assertEqual(classes["u_turn"]["suggestion"], "NO OCR")
        self.assertEqual(classes["u_turn"]["read"], 4)
        self.assertEqual(before, self.files())

        def total(**params) -> int:
            return self.client.get("/api/signs/images", params=params).json()["total"]

        self.assertEqual(total(show="text"), 3)
        self.assertEqual(total(show="no_text", class_name="u_turn"), 4)
        self.assertEqual(total(show="failed"), 1)
        self.assertEqual(total(search="sign 101"), 1)
        url = "/api/signs/detail"
        detail = self.client.get(url, params={"name": "direction_board/0.png"}).json()
        self.assertEqual(detail["text"], "SIGN 100")
        self.assertEqual(len(detail["regions"]), 1)
        self.assertEqual(detail["processed_width"], 60)
        broken = self.client.get(url, params={"name": "direction_board/broken.png"})
        self.assertTrue(broken.json()["error"])

    def test_restart_keeps_results(self) -> None:
        self.finish()
        calls = self.model.predict.call_count
        self.client = self.connect()
        self.assertEqual(self.client.get("/api/signs").json()["read"], 8)
        self.finish()
        self.assertEqual(self.model.predict.call_count, calls)

    def test_stop_and_continue(self) -> None:
        reached, release = threading.Event(), threading.Event()

        def slow(image):
            reached.set()
            release.wait(10)
            return self.read(image)

        self.model.predict.side_effect = slow
        self.client.post("/api/signs/start")
        self.assertTrue(reached.wait(10))
        self.assertEqual(self.client.post("/api/signs/start").status_code, 409)
        self.assertEqual(self.client.post("/api/signs/stop").json()["status"], "STOPPING")
        release.set()
        stopped = self.wait("INTERRUPTED")
        self.assertLess(stopped["read"], 8)
        self.assertEqual(self.client.post("/api/signs/stop").status_code, 409)
        self.assertEqual(self.finish()["read"], 8)

    def test_one_class_can_be_read_first(self) -> None:
        self.assertEqual(
            self.client.post("/api/signs/start?class_name=none").status_code, 404
        )
        reached, release = threading.Event(), threading.Event()

        def slow(image):
            reached.set()
            release.wait(10)
            return self.read(image)

        self.model.predict.side_effect = slow
        self.client.post("/api/signs/start?class_name=direction_board")
        self.assertTrue(reached.wait(10))
        # Changing the class works during a run too.
        changed = self.client.post("/api/signs/start?class_name=u_turn").json()
        self.assertEqual(changed["first"], "u_turn")
        release.set()
        self.wait("COMPLETED")
        journal = self.root / "outputs/signs_scan_all/ocr/results.jsonl"
        order = [
            json.loads(line)["image_name"].split("/")[0]
            for line in journal.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(order[:5], ["direction_board"] + ["u_turn"] * 4)

    def test_engine_failure_is_reported(self) -> None:
        self.factory.side_effect = RuntimeError("no model")
        self.client.post("/api/signs/start")
        deadline = time.monotonic() + 10
        while not (data := self.client.get("/api/signs").json())["error"]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)
        self.assertIn("no model", data["error"])

    def test_decisions_and_exports(self) -> None:
        self.finish()

        def decide(name: str, decision: str | None) -> int:
            return self.client.put(
                "/api/signs/decision", json={"class_name": name, "decision": decision}
            ).status_code

        def rows(kind: str) -> list[dict]:
            content = self.client.get("/api/signs/export", params={"kind": kind}).content
            return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))

        self.assertEqual(decide("u_turn", "NO OCR"), 200)
        self.assertEqual(decide("direction_board", "OCR"), 200)
        self.assertEqual(decide("u_turn", None), 200)
        self.assertEqual(decide("none", "OCR"), 404)
        self.assertEqual(decide("u_turn", "MAYBE"), 422)
        self.client = self.connect()
        self.assertEqual([row["final_decision"] for row in rows("classes")], ["OCR", "", ""])
        self.assertEqual(len(rows("images")), 8)

    def test_only_dataset_images_are_served(self) -> None:
        (self.root / "secret.png").write_bytes((self.input / "u_turn/0.png").read_bytes())
        url = "/api/signs/image"
        good = self.client.get(url, params={"name": "u_turn/0.png"})
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.headers["content-type"], "image/jpeg")
        for name in (
            "../secret.png",
            "u_turn/../../secret.png",
            str(self.root / "secret.png"),
            "direction_board/notes.txt",
        ):
            for path in (url, "/api/signs/detail"):
                with self.subTest(name=name, path=path):
                    response = self.client.get(path, params={"name": name})
                    self.assertEqual(response.status_code, 404)
        broken = self.client.get(url, params={"name": "direction_board/broken.png"})
        self.assertEqual(broken.status_code, 422)

    def test_without_a_dataset(self) -> None:
        app = create_app(
            ApiSettings(
                app=AppConfig(project_root=self.root), allowed_hosts=("testserver",)
            ),
            SharedEngine(paddle_ocr_factory=self.factory),
        )
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/signs").json(), {"configured": False})
            self.assertEqual(client.post("/api/signs/start").status_code, 404)

    def test_worker_processes_record_every_file(self) -> None:
        """Broken images exercise real worker processes without an OCR model."""

        folder = self.root / "broken"
        folder.mkdir()
        for number in range(5):
            (folder / f"{number}.png").write_bytes(b"broken %d" % number)
        (folder / "notes.txt").write_text("x")
        summary = BatchProcessor(
            BatchConfig(input_dir=folder, output_dir=self.output), workers=2
        ).run()
        self.assertEqual(summary.pending_files, 0)
        self.assertEqual(summary.status_counts["FAILED"], 5)
        self.assertEqual(summary.status_counts["UNSUPPORTED"], 1)

    def test_every_class_comes_up_early(self) -> None:
        names = [f"a/{number}" for number in range(50)] + ["b/0", "b/1", "c/0"]
        mixed = mix_classes(list(names))
        self.assertEqual(sorted(mixed), sorted(names))
        self.assertEqual({name[0] for name in mixed[:3]}, {"a", "b", "c"})
        self.assertEqual(mixed, mix_classes(list(names)))


if __name__ == "__main__":
    unittest.main()
