import csv
import io
import json
import re
import unittest
import weakref
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import cv2
import numpy as np

from roadsign_ocr import __main__ as cli
from roadsign_ocr import reporting
from roadsign_ocr.batch import BatchError
from roadsign_ocr.config import AppConfig, PreprocessingConfig, ReportConfig
from roadsign_ocr.evaluation import EvaluationError
from roadsign_ocr.image_loader import load_image
from roadsign_ocr.reporting import ReportError, generate_report
from test_batch import BatchTestCase

BOX_COLOR_BGR = (0xE0, 0x7D, 0x25)


class ReportTestCase(BatchTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.report_dir = self.root / "reports" / "batch"

    def generate(self, config: AppConfig | None = None, **options: object) -> str:
        path = generate_report(
            ReportConfig(self.output, self.report_dir, **options), config
        )
        self.assertEqual(path, self.report_dir / "report.md")
        self.assertEqual(list(self.report_dir.parent.glob(".report-*")), [])
        return path.read_text(encoding="utf-8")

    def data(self) -> dict:
        return json.loads((self.report_dir / "report.json").read_text("utf-8"))

    def files(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.report_dir).as_posix(): path.read_bytes()
            for path in self.report_dir.rglob("*")
            if path.is_file()
        }

    def csv_rows(self, name: str) -> list[dict[str, str]]:
        with (self.report_dir / name).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def write_truth(self, *rows: str) -> Path:
        path = self.root / "truth.csv"
        path.write_text(
            "\n".join(("image_name,ground_truth_text", *rows)) + "\n", encoding="utf-8"
        )
        return path

    def assert_outputs_are_intact(self, text: str) -> None:
        """Every PNG decodes, every link resolves, and the file list is exact."""

        files = self.files()
        self.assertEqual(sorted(self.data()["files"]), sorted(files))
        for name in files:
            if name.endswith(".png"):
                image = load_image(self.report_dir / name)
                self.assertGreater(min(image.shape[:2]), 50, name)
                self.assertGreater(float(image.std()), 0, name)
        for target in re.findall(r"\]\(([^)]+)\)", text):
            self.assertIn(unquote(target), files)


class ReportContentTests(ReportTestCase):
    def test_empty_dataset_gives_a_report_without_charts(self) -> None:
        self.run_batch()

        text = self.generate()

        self.assertIn("contains no files", text)
        self.assertIn("Not calculated: no verified ground truth", text)
        self.assertFalse(any(name.endswith(".png") for name in self.files()))
        self.assertEqual(self.csv_rows("review.csv"), [])
        self.assertEqual(self.csv_rows("summary.csv")[0]["results"], "0")
        self.assert_outputs_are_intact(text)

    def test_missing_ground_truth_is_stated_and_no_accuracy_appears(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()

        text = self.generate()

        self.assertIn("Not calculated: no verified ground truth was supplied", text)
        self.assertIn("It is not accuracy", text)
        self.assertNotIn("Exact match", text)
        self.assertEqual(self.data()["accuracy"]["status"], "NOT_CALCULATED")
        row = self.csv_rows("summary.csv")[0]
        self.assertEqual((row["cer"], row["wer"], row["exact_match_accuracy"]), ("",) * 3)
        self.assertEqual(
            {name for name in self.files() if name.startswith("charts/")},
            {
                "charts/quality_distribution.png",
                "charts/confidence_distribution.png",
                "charts/processing_time.png",
            },
        )
        self.assert_outputs_are_intact(text)

    def test_ground_truth_without_matching_images_gives_no_accuracy(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()

        text = self.generate(ground_truth_path=self.write_truth("a.png,", "b.png,STOP"))

        self.assertIn("no processed image has usable ground truth", text)
        self.assertEqual(self.data()["accuracy"]["status"], "NOT_CALCULATED")
        self.assertFalse(list((self.report_dir / "charts").glob("accuracy*")))
        self.assert_outputs_are_intact(text)

    def test_earlier_batch_evaluation_is_mentioned_but_not_reused(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch(ground_truth_path=self.write_truth("a.png,SIGN 1"))

        text = self.generate()

        self.assertIn("contains an earlier evaluation", text)
        self.assertEqual(self.data()["accuracy"]["status"], "NOT_CALCULATED")

    def test_accuracy_matches_the_batch_evaluation(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("b.png", 2)
        truth = self.write_truth("a.png,SIGN 1", "b.png,SIGN 9")
        methods = ("original", "grayscale")
        self.run_batch(preprocessing_methods=methods, ground_truth_path=truth)

        text = self.generate(ground_truth_path=truth)

        accuracy = self.data()["accuracy"]
        expected = json.loads((self.output / "evaluation.json").read_text("utf-8"))
        for key in ("by_method", "by_quality", "comparisons", "ground_truth_sha256"):
            self.assertEqual(accuracy[key], expected[key])
        # One wrong character out of twelve.
        self.assertEqual(accuracy["by_method"][0]["metrics"]["cer"], 1 / 12)
        self.assertIn("| original | 2 | 8.33% | 25.00% | 50.00% (1/2) |", text)
        self.assertEqual(float(self.csv_rows("summary.csv")[0]["cer"]), 1 / 12)
        self.assertTrue(
            {
                "charts/accuracy_by_method.png",
                "charts/accuracy_by_quality_original.png",
                "charts/accuracy_by_quality_grayscale.png",
                "charts/preprocessing_comparison.png",
                "evaluation.md",
            }
            <= self.files().keys()
        )
        self.assertEqual(
            self.data()["manual_review"][0]["reasons"],
            [
                "original: differs from ground truth",
                "grayscale: differs from ground truth",
            ],
        )
        self.assert_outputs_are_intact(text)

    def test_failed_and_unreadable_samples_are_listed(self) -> None:
        (self.input / "broken.png").write_bytes(b"bad")
        (self.input / "notes.txt").write_text("x", encoding="utf-8")
        for index, name in enumerate(("blank.png", "error.png", "fine.png", "weak.png")):
            self.add_image(name, index)

        def predict(image: np.ndarray) -> list[dict]:
            level = int(image[0, 0, 0])
            if level == 0:
                return []
            if level == 1:
                raise RuntimeError("inference | failed")
            result = self.predict(image)
            if level == 3:
                # A weak region must not be hidden by a strong average.
                result[0]["rec_texts"] = ["SPEED", "LIMIT", "2S"]
                result[0]["rec_scores"] = [0.99, 0.99, 0.55]
                result[0]["rec_polys"] *= 3
            return result

        self.model.predict.side_effect = predict
        self.run_batch()
        text = self.generate()

        data = self.data()
        self.assertEqual(
            [item["image_name"] for item in data["problem_files"]],
            ["broken.png", "error.png", "notes.txt"],
        )
        self.assertEqual([item["image_name"] for item in data["unreadable"]], ["blank.png"])
        self.assertEqual(
            {item["image_name"]: item["reasons"] for item in data["manual_review"]},
            {
                "blank.png": ["original: no text found"],
                "broken.png": ["could not be processed"],
                "error.png": ["original: OCR failed"],
                "weak.png": ["original: lowest confidence 0.55"],
            },
        )
        self.assertIn("inference \\| failed", text)
        self.assertEqual(len(self.csv_rows("review.csv")), 4)
        self.assertEqual(data["methods"][0]["timing"]["count"], 3)
        self.assert_outputs_are_intact(text)

    def test_disagreeing_methods_need_review(self) -> None:
        self.add_image("a.png", 1)
        self.model.predict.side_effect = [
            [{"rec_texts": [text], "rec_scores": [0.9]}] for text in ("Exit 14", "DXIT 14")
        ]
        self.run_batch(preprocessing_methods=("original", "clahe"))

        self.generate()

        (item,) = self.data()["manual_review"]
        self.assertEqual(item["reasons"], ["methods read different text"])
        self.assertEqual(item["texts"], {"original": "Exit 14", "clahe": "DXIT 14"})

    def test_incomplete_run_is_labelled(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("b.png", 2)
        first = self.predict(np.full((1, 1, 3), 1))
        self.model.predict.side_effect = [first, KeyboardInterrupt()]
        self.run_batch()

        text = self.generate()

        self.assertIn("not complete (status: INTERRUPTED)", text)
        self.assertIn("| Files still pending | 1 |", text)

    def test_batch_results_are_only_read(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()
        journal = self.output / "results.jsonl"
        journal.write_bytes(journal.read_bytes() + b'{"image_name": "cut')
        before = {path: path.read_bytes() for path in self.output.iterdir()}

        self.generate()

        self.assertEqual(
            before, {path: path.read_bytes() for path in self.output.iterdir()}
        )
        self.assertEqual(self.model.predict.call_count, 1)


class ReportFolderTests(ReportTestCase):
    def test_same_input_gives_identical_files(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("b.png", 2)
        self.run_batch(preprocessing_methods=("original", "upscale"))
        truth = self.write_truth("a.png,SIGN 1", "b.png,STOP")

        self.generate(ground_truth_path=truth)
        first = self.files()
        self.generate(ground_truth_path=truth, overwrite=True)

        self.assertEqual(first.keys(), self.files().keys())
        for name, content in self.files().items():
            self.assertEqual(content, first[name], name)

    def test_previous_report_is_kept_unless_overwrite_is_set(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()
        self.generate()
        (self.report_dir / "my-notes.txt").write_text("keep", encoding="utf-8")
        before = self.files()

        with self.assertRaisesRegex(ReportError, "not empty"):
            self.generate()
        self.assertEqual(self.files(), before)

        self.generate(overwrite=True, max_images=0)

        self.assertFalse((self.report_dir / "annotated").exists())
        self.assertEqual((self.report_dir / "my-notes.txt").read_text("utf-8"), "keep")

    def test_failed_rebuild_leaves_the_previous_report_intact(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()
        self.generate()
        before = self.files()

        with (
            patch.object(reporting, "_report_json", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.generate(overwrite=True)

        self.assertEqual(self.files(), before)
        self.assertEqual(list(self.report_dir.parent.glob(".report-*")), [])

    def test_tampered_file_list_cannot_delete_outside_the_report(self) -> None:
        self.run_batch()
        self.generate()
        victim = self.root / "victim.txt"
        victim.write_text("keep", encoding="utf-8")
        data = self.data()
        data["files"] += ["../../victim.txt", str(victim)]
        (self.report_dir / "report.json").write_text(json.dumps(data), encoding="utf-8")

        self.generate(overwrite=True)

        self.assertTrue(victim.exists())

    def test_invalid_locations_and_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ReportError, "No batch results"):
            self.generate()
        self.run_batch()
        for target in (self.output, self.input / "report"):
            with self.subTest(target=target), self.assertRaises(ReportError):
                generate_report(ReportConfig(self.output, target, overwrite=True))
        with self.assertRaises(EvaluationError):
            self.generate(ground_truth_path=self.root / "missing.csv")
        self.assertFalse(self.report_dir.exists())
        for options in ({"max_images": -1}, {"review_confidence_below": 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ReportConfig(self.output, self.report_dir, **options)

    def test_damaged_journal_is_reported(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()
        journal = self.output / "results.jsonl"
        journal.write_bytes(b"garbage\n" + journal.read_bytes())

        with self.assertRaisesRegex(BatchError, "damaged"):
            self.generate()


class VisualizationTests(ReportTestCase):
    def boxes_drawn(self, name: str) -> int:
        image = load_image(self.report_dir / name)[:, :, :3].astype(int)
        return int((np.abs(image - BOX_COLOR_BGR).max(axis=2) < 8).sum())

    def test_annotated_and_comparison_images_for_each_method(self) -> None:
        self.add_image("north/sign 1.png", 100)
        self.run_batch(
            preprocessing_methods=("clahe", "upscale", "original"), recursive=True
        )

        text = self.generate()

        visuals = self.data()["visualizations"]
        paths = visuals["annotated"]["north/sign 1.png"]
        self.assertEqual(len(paths), 3)
        for path in (*paths, visuals["comparisons"]["north/sign 1.png"]):
            self.assertGreater(self.boxes_drawn(path), 50, path)
        self.assert_outputs_are_intact(text)

    def test_box_is_drawn_where_the_text_was_found(self) -> None:
        path = self.input / "wide.png"
        cv2.imencode(".png", np.full((1000, 3000, 3), 90, np.uint8))[1].tofile(path)
        # The box covers the right half only, at full image resolution.
        box = [[1600, 200], [2900, 200], [2900, 800], [1600, 800]]
        self.model.predict.side_effect = lambda image: [
            {"rec_texts": ["EXIT"], "rec_scores": [0.9], "rec_polys": [box]}
        ]
        self.run_batch()
        self.generate()

        (name,) = self.data()["visualizations"]["annotated"]["wide.png"]
        image = load_image(self.report_dir / name)[:, :, :3].astype(int)
        _, columns = np.nonzero(np.abs(image - BOX_COLOR_BGR).max(axis=2) < 8)
        width = image.shape[1]
        self.assertAlmostEqual(columns.max() / width, 2900 / 3000, delta=0.03)
        self.assertAlmostEqual(columns.min() / width, 1600 / 3000, delta=0.03)

    def test_unusual_text_and_pixel_formats_are_drawn(self) -> None:
        deep = np.full((40, 60), 30000, np.uint16)
        clear = np.full((40, 60, 4), 120, np.uint8)
        for name, image in (("deep.png", deep), ("clear.png", clear)):
            cv2.imencode(".png", image)[1].tofile(self.input / name)
        self.model.predict.side_effect = lambda image: [
            {"rec_texts": ["$5 toll $x^ 停车 {", ""], "rec_scores": [0.9, 0.0]}
        ]
        self.run_batch()

        text = self.generate()

        self.assertEqual(len(self.data()["visualizations"]["annotated"]), 2)
        self.assert_outputs_are_intact(text)

    def test_limit_prefers_images_that_need_review(self) -> None:
        for index in range(4):
            self.add_image(f"{index}.png", index)

        def predict(image: np.ndarray) -> list[dict]:
            return [] if image[0, 0, 0] == 3 else self.predict(image)

        self.model.predict.side_effect = predict
        self.run_batch()

        text = self.generate(max_images=2)

        self.assertEqual(
            list(self.data()["visualizations"]["annotated"]), ["0.png", "3.png"]
        )
        self.assertIn("2 of 4 images with OCR results are shown", text)

    def test_changed_or_missing_originals_are_reported_not_drawn(self) -> None:
        for index, name in enumerate(("changed.png", "gone.png", "same.png")):
            self.add_image(name, index)
        self.run_batch()
        self.add_image("changed.png", 99)
        (self.input / "gone.png").unlink()

        text = self.generate()

        visuals = self.data()["visualizations"]
        self.assertEqual(list(visuals["annotated"]), ["same.png"])
        reasons = {item["image_name"]: item["reason"] for item in visuals["skipped"]}
        self.assertIn("has changed", reasons["changed.png"])
        self.assertIn("no longer in the input", reasons["gone.png"])
        self.assertIn("could not be shown", text)

    def test_preprocessing_uses_the_settings_saved_by_the_batch(self) -> None:
        self.add_image("a.png", 1)
        config = AppConfig(preprocessing=PreprocessingConfig(upscale_scale=3.0))
        self.run_batch(config, preprocessing_methods=("upscale",))

        self.generate()

        self.assertEqual(self.data()["visualizations"]["skipped"], [])

    def test_source_images_are_not_accumulated(self) -> None:
        for index in range(5):
            self.add_image(f"{index}.png", index)
        self.run_batch(preprocessing_methods=("original", "clahe"))
        loaded: list[weakref.ref] = []

        def tracking_loader(path: Path) -> np.ndarray:
            self.assertEqual([ref for ref in loaded if ref() is not None], [])
            image = load_image(path)
            loaded.append(weakref.ref(image))
            return image

        with patch.object(reporting, "load_image", tracking_loader):
            self.generate()

        self.assertEqual(len(loaded), 5)


class ReportCommandTests(ReportTestCase):
    def call(self, *extra: str) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        arguments = [
            "report",
            "--batch",
            str(self.output),
            "--output",
            str(self.report_dir),
        ]
        with redirect_stdout(output), redirect_stderr(errors):
            code = cli.main([*arguments, *extra])
        return code, output.getvalue(), errors.getvalue()

    def test_command_writes_a_report_and_reports_errors(self) -> None:
        code, _, errors = self.call()
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("No batch results", errors)

        self.add_image("a.png", 1)
        self.run_batch()
        code, output, _ = self.call("--max-images", "0")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("report.md", output)
        self.assertFalse((self.report_dir / "annotated").exists())

        self.assertEqual(self.call()[0], cli.EXIT_ERROR)
        self.assertEqual(self.call("--overwrite")[0], cli.EXIT_OK)


if __name__ == "__main__":
    unittest.main()
