import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from roadsign_ocr import __main__ as cli
from roadsign_ocr.batch import RunStatus
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.signs import (
    CHECK_FOR_TEXT,
    DEFAULT_CLASSES,
    SignError,
    check_speed,
    run_signs,
    scan_classes,
)


class SignTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.dataset = self.root / "dataset"
        self.output = self.root / "out"
        self.texts = {50: "50", 80: "60", 120: "Pune 45 km\nNH 48", 160: "=1+1 <b>"}
        self.model = Mock()
        self.model.predict.side_effect = lambda image: [
            {
                "rec_texts": self.texts[int(image[0, 0, 0])].split("\n"),
                "rec_scores": [0.9] * len(self.texts[int(image[0, 0, 0])].split("\n")),
                "rec_polys": [[[0, 0], [5, 0], [5, 5], [0, 5]]]
                * len(self.texts[int(image[0, 0, 0])].split("\n")),
            }
        ]
        self.engine = PaddleOCREngine(paddle_ocr_factory=Mock(return_value=self.model))
        self.add("Speed_Limit_50", "a.png", 50)
        self.add("Speed_Limit_80", "a.png", 80)
        self.add("Direction_Board_Green", "a.png", 120)
        self.add("Text_Info_Board", "a.png", 160)
        self.add("U_Turn", "a.png", 50)

    def add(self, folder: str, name: str, level: int) -> None:
        (self.dataset / folder).mkdir(parents=True, exist_ok=True)
        image = np.full((300, 300, 3), level, np.uint8)
        cv2.imwrite(str(self.dataset / folder / name), image)

    def run_once(self, **options):
        return run_signs(self.dataset, self.output, engine=self.engine, **options)

    def rows(self) -> dict[str, dict[str, str]]:
        with (self.output / "sign_text.csv").open(encoding="utf-8-sig", newline="") as file:
            return {row["sign_class"]: row for row in csv.DictReader(file)}

    def test_class_groups(self) -> None:
        self.assertEqual(len(DEFAULT_CLASSES), 17)
        self.assertEqual(len(CHECK_FOR_TEXT), 13)
        self.assertFalse(set(DEFAULT_CLASSES) & set(CHECK_FOR_TEXT))

    def test_speed_check(self) -> None:
        for sign_class, text, expected in (
            ("Speed_Limit_50", "50", "MATCH"),
            ("Speed_Limit_50", "SPEED 50 km/h", "MATCH"),
            ("Speed_Limit_50", "५०", "MATCH"),
            ("Speed_Limit_50", "150", "DIFFERENT NUMBER"),
            ("Speed_Limit_50", "", "NO NUMBER READ"),
            ("Stop", "50", ""),
        ):
            with self.subTest(sign_class=sign_class, text=text):
                self.assertEqual(check_speed(sign_class, text), expected)

    def test_reads_only_text_classes_and_extracts_fields(self) -> None:
        report, status = self.run_once()
        self.assertIs(status, RunStatus.COMPLETED)
        rows = self.rows()
        self.assertNotIn("U_Turn", rows)
        self.assertEqual(rows["Speed_Limit_50"]["speed_check"], "MATCH")
        self.assertEqual(rows["Speed_Limit_80"]["speed_check"], "DIFFERENT NUMBER")
        board = rows["Direction_Board_Green"]
        self.assertEqual(board["ocr_text"], "Pune 45 km NH 48")
        self.assertEqual((board["distances"], board["highway_numbers"]), ("45 km", "NH 48"))
        self.assertEqual(board["result"], "")
        self.assertTrue(rows["Text_Info_Board"]["ocr_text"].startswith("'="))
        page = report.read_text(encoding="utf-8")
        self.assertIn("Not checked yet", page)
        self.assertIn("&lt;b&gt;", page)
        self.assertIn("No images found for: Direction_Board_Blue", page)

    def test_rerun_adds_accuracy_without_ocr_or_losing_typed_text(self) -> None:
        self.run_once()
        calls = self.model.predict.call_count
        truth = self.output / "ground_truth.csv"
        typed = (
            "image_name,ground_truth_text\n"
            "Direction_Board_Green/a.png,PUNE 45 KM NH 48\nSpeed_Limit_80/a.png,80\n"
        )
        truth.write_text(typed, encoding="utf-8")
        report, _ = self.run_once()
        self.assertEqual(self.model.predict.call_count, calls)
        self.assertEqual(truth.read_text(encoding="utf-8"), typed)
        rows = self.rows()
        self.assertEqual(rows["Direction_Board_Green"]["result"], "CORRECT")
        self.assertEqual(rows["Speed_Limit_80"]["result"], "WRONG")
        self.assertEqual(rows["Speed_Limit_50"]["result"], "")
        self.assertIn("1 of 2", report.read_text(encoding="utf-8"))

    def test_sample_is_limited_and_originals_are_unchanged(self) -> None:
        for number in range(6):
            self.add("Speed_Limit_50", f"{number}.png", 50)
        before = {p: p.read_bytes() for p in self.dataset.rglob("*.png")}
        self.run_once(per_class=3)
        self.assertEqual(len(list((self.output / "sample/Speed_Limit_50").iterdir())), 3)
        self.assertEqual(before, {p: p.read_bytes() for p in self.dataset.rglob("*.png")})
        with self.assertRaisesRegex(SignError, "other settings"):
            self.run_once(per_class=4)

    def test_damaged_image_is_reported(self) -> None:
        (self.dataset / "Speed_Limit_50" / "a.png").write_bytes(b"broken")
        report, _ = self.run_once()
        self.assertTrue(self.rows()["Speed_Limit_50"]["error"])
        self.assertIn("Failed:", report.read_text(encoding="utf-8"))

    def test_bad_folders(self) -> None:
        with self.assertRaisesRegex(SignError, "does not exist"):
            run_signs(self.root / "none", self.output)
        with self.assertRaisesRegex(SignError, "outside"):
            run_signs(self.dataset, self.dataset / "out")
        with self.assertRaisesRegex(SignError, "class folders"):
            run_signs(self.dataset / "U_Turn", self.output)

    def test_scan_suggests_classes(self) -> None:
        self.texts |= {10: "P", 200: ""}
        for number in range(4):
            self.add("parking", f"{number}.png", 10)
        for number in range(3):
            self.add("stop", f"{number}.png", 200)
        self.add("stop", "with_text.png", 120)
        (self.dataset / "empty").mkdir()
        before = {p: p.read_bytes() for p in self.dataset.rglob("*.png")}
        report, status = scan_classes(self.dataset, self.output, engine=self.engine)
        self.assertIs(status, RunStatus.COMPLETED)
        with (self.output / "classes.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = {row["class"]: row for row in csv.DictReader(file)}
        self.assertEqual(rows["Direction_Board_Green"]["suggestion"], "OCR")
        # Identical to the Speed_Limit_50 image, so it is not read again.
        self.assertEqual(rows["U_Turn"]["images_with_text"], "1")
        self.assertEqual(rows["parking"]["suggestion"], "NO OCR")
        self.assertEqual(rows["stop"]["images_checked"], "4")
        self.assertEqual(rows["stop"]["suggestion"], "CHECK")
        self.assertEqual(rows["empty"]["images_checked"], "0")
        self.assertEqual(before, {p: p.read_bytes() for p in self.dataset.rglob("*.png")})
        self.assertIn("every image", report.read_text(encoding="utf-8"))
        calls = self.model.predict.call_count
        scan_classes(self.dataset, self.output, engine=self.engine)
        self.assertEqual(self.model.predict.call_count, calls)

    def test_scan_sample(self) -> None:
        for number in range(5):
            self.add("U_Turn", f"{number}.png", 50 if number % 2 else 80)
        report, _ = scan_classes(self.dataset, self.output, 2, engine=self.engine)
        with (self.output / "classes.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = {row["class"]: row for row in csv.DictReader(file)}
        self.assertEqual(rows["U_Turn"]["images_checked"], "2")
        self.assertIn("up to 2 images", report.read_text(encoding="utf-8"))

    def test_command_line(self) -> None:
        result = (self.output / "report.html", RunStatus.COMPLETED)
        with patch.object(cli, "run_signs", return_value=result) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli.main(
                    ["signs", "--dataset", "x", "--language", "hindi-marathi"]
                )
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.args[4], "hindi-marathi")


if __name__ == "__main__":
    unittest.main()
