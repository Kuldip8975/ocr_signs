import csv
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import weakref
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from roadsign_ocr import __main__ as cli
from roadsign_ocr import batch as batch_module
from roadsign_ocr.batch import (
    BatchError,
    BatchProcessor,
    BatchSummary,
    RunStatus,
)
from roadsign_ocr.config import AppConfig, BatchConfig, PreprocessingConfig
from roadsign_ocr.evaluation import EvaluationError
from roadsign_ocr.image_loader import load_image
from roadsign_ocr.ocr_engine import PaddleOCREngine


def fake_text(image: np.ndarray) -> str:
    """Mock OCR: name the sign after its solid gray level."""

    return f"SIGN {int(image[0, 0, 0])}"


class BatchTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.input = self.root / "input"
        self.output = self.root / "output"
        self.input.mkdir()
        self.model = Mock()
        self.model.predict.side_effect = self.predict
        self.factory = Mock(return_value=self.model)
        # Expected failures are asserted on; keep their tracebacks off the console.
        package_logger = logging.getLogger("roadsign_ocr")
        package_logger.propagate = False
        quiet = logging.NullHandler()
        package_logger.addHandler(quiet)
        self.addCleanup(package_logger.removeHandler, quiet)
        self.addCleanup(setattr, package_logger, "propagate", True)

    @staticmethod
    def predict(image: np.ndarray) -> list[dict]:
        return [
            {
                "rec_texts": [fake_text(image)],
                "rec_scores": [0.9],
                "rec_polys": [[[0, 0], [5, 0], [5, 5], [0, 5]]],
            }
        ]

    def add_image(self, name: str, level: int) -> Path:
        path = self.input / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((20, 30, 3), level, dtype=np.uint8)
        cv2.imencode(".png", image)[1].tofile(path)
        return path

    def run_batch(
        self, config: AppConfig | None = None, **options: object
    ) -> BatchSummary:
        """Run with a new engine each time, as a separate process would."""

        return BatchProcessor(
            BatchConfig(self.input, self.output, **options),
            config,
            PaddleOCREngine(paddle_ocr_factory=self.factory),
        ).run()

    def records(self) -> dict[str, dict]:
        data = json.loads((self.output / "results.json").read_text(encoding="utf-8"))
        return {record["image_name"]: record for record in data}

    def rows(self, name: str = "results.csv") -> list[dict[str, str]]:
        with (self.output / name).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))


class BatchProcessingTests(BatchTestCase):
    def test_processes_folder_with_one_engine_and_writes_all_outputs(self) -> None:
        for index in range(3):
            self.add_image(f"sign-{index}.png", 100 + index)
        originals = {path: path.read_bytes() for path in self.input.iterdir()}

        summary = self.run_batch(preprocessing_methods=("original", "grayscale"))

        self.factory.assert_called_once()
        self.assertEqual(self.model.predict.call_count, 6)
        self.assertEqual(summary.run_status, RunStatus.COMPLETED)
        self.assertEqual(summary.status_counts["COMPLETED"], 3)
        self.assertEqual((summary.pending_files, summary.processed_this_run), (0, 3))
        self.assertEqual(summary.method_statistics["grayscale"]["results"], 3)
        self.assertGreater(summary.elapsed_seconds, 0)
        self.assertEqual(summary.evaluation, "NOT_REQUESTED")

        rows = self.rows()
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["text"], "SIGN 100")
        self.assertEqual(rows[1]["preprocessing_method"], "grayscale")
        record = self.records()["sign-2.png"]
        self.assertEqual(record["quality"]["label"], "LOW_RESOLUTION")
        self.assertEqual(record["results"][0]["regions"][0]["text"], "SIGN 102")
        self.assertEqual(self.rows("errors.csv"), [])
        saved = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["run_status"], "COMPLETED")
        self.assertIn("[3/3 100%]", (self.output / "batch.log").read_text("utf-8"))
        self.assertFalse(list(self.output.glob("evaluation*")))
        self.assertFalse(list(self.output.glob("*.tmp")))
        self.assertEqual(
            originals, {path: path.read_bytes() for path in self.input.iterdir()}
        )

    def test_average_time_excludes_model_loading_and_failed_files(self) -> None:
        self.add_image("sign.png", 1)
        (self.input / "broken.png").write_bytes(b"bad")

        def slow_factory(**kwargs: object) -> Mock:
            time.sleep(0.5)
            return self.model

        self.factory.side_effect = slow_factory
        first = self.run_batch()
        only_failures = self.run_batch(resume=True)

        self.assertGreaterEqual(first.model_initialization_seconds, 0.45)
        self.assertGreater(first.average_seconds_per_completed_image, 0)
        self.assertLess(first.average_seconds_per_completed_image, 0.4)
        self.assertIsNone(only_failures.average_seconds_per_completed_image)

    def test_empty_folder_completes_without_loading_a_model(self) -> None:
        summary = self.run_batch()

        self.assertEqual(summary.run_status, RunStatus.COMPLETED)
        self.assertEqual(self.records(), {})
        self.factory.assert_not_called()

    def test_subfolders_are_only_searched_when_recursive(self) -> None:
        self.add_image("a.png", 10)
        self.add_image("north/a.png", 20)
        (self.input / ".gitkeep").touch()

        flat = self.run_batch()
        nested = self.run_batch(recursive=True, resume=True)

        self.assertEqual(flat.discovered_files, 1)
        self.assertEqual((nested.discovered_files, nested.reused_files), (2, 1))
        self.assertEqual(self.records()["north/a.png"]["results"][0]["text"], "SIGN 20")

    def test_unicode_names_are_preserved(self) -> None:
        self.add_image("road-sign-你好.png", 10)

        self.run_batch()

        self.assertEqual(self.rows()[0]["image_name"], "road-sign-你好.png")
        self.assertIn("road-sign-你好.png", self.records())

    def test_only_one_decoded_image_is_alive_at_a_time(self) -> None:
        for index in range(6):
            self.add_image(f"{index}.png", index)
        loaded: list[weakref.ref] = []

        def tracking_loader(path: Path) -> np.ndarray:
            self.assertEqual([ref for ref in loaded if ref() is not None], [])
            image = load_image(path)
            loaded.append(weakref.ref(image))
            return image

        # The mock would otherwise keep every array it was called with.
        model = type("Model", (), {"predict": staticmethod(self.predict)})()
        self.factory.return_value = model
        with patch.object(batch_module, "load_image", tracking_loader):
            summary = self.run_batch(preprocessing_methods=("original", "clahe"))

        self.assertEqual(len(loaded), 6)
        self.assertEqual(summary.status_counts["COMPLETED"], 6)

    def test_status_file_is_updated_after_each_batch(self) -> None:
        for index in range(5):
            self.add_image(f"{index}.png", index)
        pending: list[int] = []

        def predict(image: np.ndarray) -> list[dict]:
            status = json.loads((self.output / "summary.json").read_text("utf-8"))
            self.assertEqual(status["run_status"], "RUNNING")
            pending.append(status["pending_files"])
            return self.predict(image)

        self.model.predict.side_effect = predict
        self.run_batch(AppConfig(batch_size=2))

        self.assertEqual(pending, [5, 5, 3, 3, 1])


class BatchErrorTests(BatchTestCase):
    def test_corrupt_and_unsupported_files_are_recorded_and_do_not_stop(self) -> None:
        (self.input / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
        (self.input / "empty.jpg").touch()
        (self.input / "notes.txt").write_text("hello", encoding="utf-8")
        self.add_image("sign.png", 50)

        summary = self.run_batch()

        self.assertEqual(
            summary.status_counts,
            {"COMPLETED": 1, "FAILED": 2, "DUPLICATE": 0, "UNSUPPORTED": 1},
        )
        errors = {row["image_name"]: row for row in self.rows("errors.csv")}
        self.assertEqual(set(errors), {"broken.png", "empty.jpg", "notes.txt"})
        self.assertIn("corrupt", errors["broken.png"]["error"])
        self.assertIn(".txt", errors["notes.txt"]["error"])
        self.assertEqual(len(self.rows()), 4)
        log = (self.output / "batch.log").read_text("utf-8")
        self.assertIn("WARNING roadsign_ocr.batch: [1/4  25%] FAILED broken.png", log)

    def test_file_deleted_during_the_run_is_recorded(self) -> None:
        self.add_image("a.png", 1)
        doomed = self.add_image("b.png", 2)

        def predict(image: np.ndarray) -> list[dict]:
            doomed.unlink(missing_ok=True)
            return self.predict(image)

        self.model.predict.side_effect = predict
        summary = self.run_batch()

        self.assertEqual(summary.status_counts["FAILED"], 1)
        self.assertIn("does not exist", self.records()["b.png"]["error"])

    def test_inference_failure_is_recorded_per_method_and_retried_on_resume(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("b.png", 2)
        self.model.predict.side_effect = [
            self.predict(np.full((1, 1, 3), 1)),
            RuntimeError("temporary failure"),
            self.predict(np.full((1, 1, 3), 2)),
            self.predict(np.full((1, 1, 3), 2)),
        ]
        methods = ("original", "grayscale")

        first = self.run_batch(preprocessing_methods=methods)
        (error,) = self.rows("errors.csv")
        self.model.predict.side_effect = self.predict
        second = self.run_batch(preprocessing_methods=methods, resume=True)

        self.assertEqual(first.status_counts["FAILED"], 1)
        self.assertEqual(
            (error["image_name"], error["preprocessing_method"]), ("a.png", "grayscale")
        )
        self.assertIn("temporary failure", error["error"])
        self.assertEqual(second.status_counts["FAILED"], 0)
        self.assertEqual((second.processed_this_run, second.reused_files), (1, 1))
        self.assertEqual(len(self.rows()), 4)

    def test_preprocessing_failure_does_not_stop_other_methods(self) -> None:
        self.add_image("a.png", 1)
        config = AppConfig(preprocessing=PreprocessingConfig(upscale_max_dimension=64))

        with patch.object(
            cv2, "createCLAHE", side_effect=cv2.error("simulated failure")
        ):
            self.run_batch(config, preprocessing_methods=("clahe", "original"))

        clahe, original = self.records()["a.png"]["results"]
        self.assertIn("simulated failure", clahe["error"])
        self.assertEqual(original["text"], "SIGN 1")

    def test_engine_start_failure_aborts_instead_of_failing_every_image(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("b.png", 2)
        self.factory.side_effect = RuntimeError("no model files")

        with self.assertRaisesRegex(BatchError, "no model files"):
            self.run_batch()

        status = json.loads((self.output / "summary.json").read_text("utf-8"))
        self.assertEqual((status["run_status"], status["pending_files"]), ("ABORTED", 2))
        self.assertEqual(self.records(), {})
        self.factory.side_effect = None
        self.assertEqual(self.run_batch(resume=True).status_counts["COMPLETED"], 2)

    def test_invalid_settings_are_rejected(self) -> None:
        with self.assertRaises(BatchError):
            self.run_batch(preprocessing_methods=("magic",))
        for options in (
            {"preprocessing_methods": ()},
            {"preprocessing_methods": ("original", "original")},
            {"preprocessing_methods": "original"},
            {"resume": True, "overwrite": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BatchConfig(self.input, self.output, **options)

    def test_unsafe_or_missing_folders_are_rejected(self) -> None:
        for source, target in (
            (self.root / "absent", self.output),
            (self.input, self.input),
            (self.input, self.input / "results"),
        ):
            with self.subTest(target=target), self.assertRaises(BatchError):
                BatchProcessor(BatchConfig(source, target)).run()
        self.assertEqual(list(self.input.iterdir()), [])
        self.assertFalse(self.output.exists())


class DuplicateTests(BatchTestCase):
    def test_identical_files_are_recorded_but_ocred_once(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("copy.png", 1)
        self.add_image("other.png", 2)

        summary = self.run_batch()

        self.assertEqual(self.model.predict.call_count, 2)
        self.assertEqual(summary.status_counts["DUPLICATE"], 1)
        copy = self.records()["copy.png"]
        self.assertEqual((copy["status"], copy["duplicate_of"]), ("DUPLICATE", "a.png"))
        self.assertEqual(copy["sha256"], self.records()["a.png"]["sha256"])
        self.assertEqual(self.run_batch(resume=True).processed_this_run, 0)

    def test_duplicates_can_be_processed_when_requested(self) -> None:
        self.add_image("a.png", 1)
        self.add_image("copy.png", 1)

        summary = self.run_batch(process_duplicates=True)

        self.assertEqual(summary.status_counts["COMPLETED"], 2)

    def test_copy_is_processed_when_the_first_file_fails(self) -> None:
        first = self.add_image("a.png", 1)
        self.add_image("copy.png", 1)

        def loader(path: Path) -> np.ndarray:
            first.unlink(missing_ok=True)
            return load_image(path)

        with patch.object(batch_module, "load_image", loader):
            self.run_batch()

        records = self.records()
        self.assertEqual(records["a.png"]["status"], "FAILED")
        self.assertEqual(records["copy.png"]["status"], "COMPLETED")

    def test_finished_file_stays_representative_when_an_earlier_copy_appears(
        self,
    ) -> None:
        self.add_image("b.png", 1)
        self.run_batch()
        self.add_image("a.png", 1)

        self.run_batch(resume=True)

        self.assertEqual(self.records()["a.png"]["duplicate_of"], "b.png")
        self.assertEqual(self.model.predict.call_count, 1)


class ResumeTests(BatchTestCase):
    def add_images(self, count: int) -> None:
        for index in range(count):
            self.add_image(f"{index}.png", index)

    def test_interrupted_run_is_saved_and_resumed_without_repeats(self) -> None:
        self.add_images(5)
        outputs = [self.predict(np.full((1, 1, 3), index)) for index in range(2)]
        self.model.predict.side_effect = [*outputs, KeyboardInterrupt()]

        first = self.run_batch()

        self.assertEqual(first.run_status, RunStatus.INTERRUPTED)
        self.assertEqual((first.processed_this_run, first.pending_files), (2, 3))
        self.assertEqual(len(self.rows()), 2)

        self.model.predict.reset_mock()
        self.model.predict.side_effect = self.predict
        second = self.run_batch(resume=True)

        self.assertEqual(self.model.predict.call_count, 3)
        self.assertEqual(second.run_status, RunStatus.COMPLETED)
        self.assertEqual((second.reused_files, second.processed_this_run), (2, 3))
        self.assertEqual(
            [row["text"] for row in self.rows()], [f"SIGN {i}" for i in range(5)]
        )
        self.assertEqual(
            len((self.output / "results.jsonl").read_bytes().splitlines()), 5
        )

    def test_killed_process_keeps_finished_results(self) -> None:
        self.add_images(4)
        script = textwrap.dedent(
            """
            import os, sys
            from roadsign_ocr.batch import BatchProcessor
            from roadsign_ocr.config import BatchConfig
            from roadsign_ocr.ocr_engine import PaddleOCREngine

            class Model:
                calls = 0
                def predict(self, image):
                    self.calls += 1
                    if self.calls == 3:
                        os._exit(9)
                    return [{"rec_texts": [f"SIGN {image[0, 0, 0]}"]}]

            engine = PaddleOCREngine(paddle_ocr_factory=lambda **kwargs: Model())
            BatchProcessor(BatchConfig(sys.argv[1], sys.argv[2]), engine=engine).run()
            """
        )
        source = Path(__file__).resolve().parents[1] / "src"
        process = subprocess.run(
            [sys.executable, "-c", script, str(self.input), str(self.output)],
            env={**os.environ, "PYTHONPATH": str(source)},
            capture_output=True,
        )

        self.assertEqual(process.returncode, 9, process.stderr)
        status = json.loads((self.output / "summary.json").read_text("utf-8"))
        self.assertEqual(status["run_status"], "RUNNING")
        self.assertFalse((self.output / "results.csv").exists())

        summary = self.run_batch(resume=True)

        self.assertEqual((summary.reused_files, summary.processed_this_run), (2, 2))
        self.assertEqual(len(self.rows()), 4)

    def test_incomplete_last_record_is_dropped_and_redone(self) -> None:
        self.add_images(3)
        self.run_batch()
        journal = self.output / "results.jsonl"
        for cut in (1, 40):
            with self.subTest(cut=cut):
                journal.write_bytes(journal.read_bytes()[:-cut])

                summary = self.run_batch(resume=True)

                self.assertEqual(
                    (summary.reused_files, summary.processed_this_run), (2, 1)
                )
                self.assertEqual(len(self.records()), 3)

    def test_damage_inside_the_journal_is_reported_and_left_alone(self) -> None:
        self.add_images(3)
        self.run_batch()
        journal = self.output / "results.jsonl"
        damaged = b"garbage\n" + journal.read_bytes()
        journal.write_bytes(damaged)

        with self.assertRaisesRegex(BatchError, "damaged"):
            self.run_batch(resume=True)

        self.assertEqual(journal.read_bytes(), damaged)

    def test_changed_new_and_removed_files_are_handled_on_resume(self) -> None:
        self.add_images(3)
        self.run_batch()
        self.add_image("0.png", 200)
        (self.input / "1.png").unlink()
        self.add_image("new.png", 201)

        summary = self.run_batch(resume=True)

        self.assertEqual((summary.reused_files, summary.processed_this_run), (1, 2))
        self.assertEqual(summary.no_longer_in_input, 1)
        texts = {row["image_name"]: row["text"] for row in self.rows()}
        self.assertEqual(
            texts,
            {
                "0.png": "SIGN 200",
                "1.png": "SIGN 1",
                "2.png": "SIGN 2",
                "new.png": "SIGN 201",
            },
        )

    def test_changed_file_stays_pending_when_resume_is_interrupted(self) -> None:
        self.add_images(2)
        self.run_batch()
        self.add_image("1.png", 200)
        self.model.predict.side_effect = KeyboardInterrupt()

        summary = self.run_batch(resume=True)

        self.assertEqual((summary.pending_files, summary.reused_files), (1, 1))

    def test_interrupt_just_after_saving_still_counts_the_image(self) -> None:
        self.add_images(2)
        fsync = os.fsync

        def interrupt_after_first_record(descriptor: int) -> None:
            fsync(descriptor)
            journal = self.output / "results.jsonl"
            if journal.exists() and journal.stat().st_size:
                patcher.stop()
                raise KeyboardInterrupt

        patcher = patch.object(batch_module.os, "fsync", interrupt_after_first_record)
        patcher.start()
        summary = self.run_batch()

        self.assertEqual(summary.run_status, RunStatus.INTERRUPTED)
        self.assertEqual((summary.processed_this_run, summary.pending_files), (1, 1))
        self.assertEqual(len(self.rows()), 1)

    def test_resume_rejects_changed_settings(self) -> None:
        self.add_images(1)
        self.run_batch()

        with self.assertRaisesRegex(BatchError, "preprocessing_methods"):
            self.run_batch(resume=True, preprocessing_methods=("clahe",))

        # Batch size does not affect results.
        self.run_batch(AppConfig(batch_size=9), resume=True)


class ExistingOutputTests(BatchTestCase):
    def test_existing_results_are_kept_unless_overwrite_is_set(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()
        before = {path: path.read_bytes() for path in self.output.iterdir()}
        unrelated = self.output / "my-notes.txt"
        unrelated.write_text("keep", encoding="utf-8")

        with self.assertRaisesRegex(BatchError, "already exists"):
            self.run_batch()
        self.assertEqual(before, {path: path.read_bytes() for path in before})

        summary = self.run_batch(overwrite=True, preprocessing_methods=("clahe",))

        self.assertEqual(summary.processed_this_run, 1)
        self.assertEqual(self.rows()[0]["preprocessing_method"], "clahe")
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep")

    def test_files_from_something_else_are_never_resumed_over(self) -> None:
        self.output.mkdir()
        foreign = self.output / "results.csv"
        foreign.write_text("mine", encoding="utf-8")

        for options in ({}, {"resume": True}):
            with self.subTest(options=options), self.assertRaises(BatchError):
                self.run_batch(**options)
        self.assertEqual(foreign.read_text(encoding="utf-8"), "mine")

    def test_second_run_in_the_same_folder_is_refused(self) -> None:
        self.add_image("a.png", 1)
        self.run_batch()

        with batch_module._exclusive_lock(self.output / "batch.lock"):
            with self.assertRaisesRegex(BatchError, "Another batch run"):
                self.run_batch(resume=True)

    def test_locked_output_file_is_reported_without_losing_results(self) -> None:
        self.add_image("a.png", 1)
        replace = os.replace

        def locked(source: Path, target: Path) -> None:
            if Path(target).name == "results.csv":
                raise PermissionError("open in Excel")
            replace(source, target)

        with patch.object(batch_module.os, "replace", locked):
            with self.assertRaisesRegex(BatchError, "open in Excel"):
                self.run_batch()

        self.assertEqual(self.run_batch(resume=True).processed_this_run, 0)
        self.assertEqual(len(self.rows()), 1)


class BatchEvaluationTests(BatchTestCase):
    def write_truth(self, *rows: str) -> Path:
        path = self.root / "truth.csv"
        path.write_text(
            "\n".join(("image_name,ground_truth_text", *rows)) + "\n", encoding="utf-8"
        )
        return path

    def report(self) -> dict:
        return json.loads((self.output / "evaluation.json").read_text("utf-8"))

    def test_verified_ground_truth_produces_a_report(self) -> None:
        self.add_image("a.png", 1)
        (self.input / "broken.png").write_bytes(b"not a png")
        self.add_image("unverified.png", 3)
        truth = self.write_truth("a.png,SIGN 1", "broken.png,STOP")

        summary = self.run_batch(ground_truth_path=truth)

        self.assertEqual(summary.evaluation, "REPORT_WRITTEN")
        report = self.report()
        metrics = report["by_method"][0]["metrics"]
        self.assertEqual((metrics["evaluated_images"], metrics["failed"]), (2, 1))
        self.assertEqual(metrics["exact_match_accuracy"], 0.5)
        self.assertEqual(report["predictions_without_ground_truth"], ["unverified.png"])

    def test_unverified_images_get_no_accuracy(self) -> None:
        self.add_image("a.png", 1)

        summary = self.run_batch(ground_truth_path=self.write_truth("a.png,"))

        self.assertEqual(summary.evaluation, "NO_VERIFIED_IMAGES")
        self.assertEqual(self.report()["by_method"], [])

    def test_bad_ground_truth_stops_before_any_work(self) -> None:
        self.add_image("a.png", 1)

        with self.assertRaises(EvaluationError):
            self.run_batch(ground_truth_path=self.root / "missing.csv")

        self.assertFalse(self.output.exists())

    def test_interrupted_run_is_not_evaluated(self) -> None:
        self.add_image("a.png", 1)
        self.model.predict.side_effect = KeyboardInterrupt()

        summary = self.run_batch(ground_truth_path=self.write_truth("a.png,SIGN 1"))

        self.assertEqual(summary.evaluation, "SKIPPED_RUN_INCOMPLETE")
        self.assertFalse((self.output / "evaluation.json").exists())


class CommandLineTests(BatchTestCase):
    def call(self, *extra: str) -> tuple[int, str]:
        errors = io.StringIO()
        arguments = ["batch", "--input", str(self.input), "--output", str(self.output)]
        engine = PaddleOCREngine(paddle_ocr_factory=self.factory)
        with (
            patch.object(batch_module, "PaddleOCREngine", return_value=engine),
            patch.object(cli.signal, "signal"),
            redirect_stdout(io.StringIO()),
            redirect_stderr(errors),
        ):
            return cli.main([*arguments, *extra]), errors.getvalue()

    def test_exit_codes_and_progress(self) -> None:
        self.add_image("a.png", 1)
        code, output = self.call("--methods", "original", "clahe", "--batch-size", "1")
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("[1/1 100%] COMPLETED a.png", output)

        code, output = self.call()
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("already exists", output)

        (self.input / "bad.png").write_bytes(b"bad")
        code, _ = self.call("--methods", "original", "clahe", "--resume")
        self.assertEqual(code, cli.EXIT_IMAGES_FAILED)

        self.model.predict.side_effect = KeyboardInterrupt()
        code, _ = self.call("--overwrite")
        self.assertEqual(code, cli.EXIT_INTERRUPTED)

    def test_invalid_batch_size_is_reported(self) -> None:
        code, output = self.call("--batch-size", "0")

        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("Batch size", output)


class FileReplacementTests(unittest.TestCase):
    def test_status_file_can_be_replaced_while_someone_reads_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text("old", encoding="utf-8")
            reader = path.open(encoding="utf-8")
            timer = threading.Timer(0.3, reader.close)
            timer.start()
            try:
                batch_module._write_atomic(path, lambda file: file.write("new"))
            finally:
                timer.join()

            self.assertEqual(path.read_text("utf-8"), "new")


if __name__ == "__main__":
    unittest.main()
