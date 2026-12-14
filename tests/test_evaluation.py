import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from roadsign_ocr.config import AppConfig, EvaluationConfig
from roadsign_ocr.evaluation import (
    EvaluationError,
    GroundTruth,
    OCRPrediction,
    SampleStatus,
    character_error_rate,
    edit_distance,
    evaluate,
    is_exact_match,
    load_ground_truth,
    normalize_text,
    word_error_rate,
)
from roadsign_ocr.evaluation_report import (
    format_json,
    format_markdown,
    format_samples_csv,
    write_report,
)
from roadsign_ocr.ocr_engine import parse_paddle_result
from roadsign_ocr.quality_analyzer import ImageQuality

NO_PUNCTUATION = EvaluationConfig(ignore_punctuation=True)


class TextMetricTests(unittest.TestCase):
    def test_normalization_rules(self) -> None:
        self.assertEqual(normalize_text("  Main\tSt.\r\nEXIT "), "main st. exit")
        self.assertEqual(normalize_text("ＳＴＯＰ"), "stop")
        self.assertEqual(normalize_text("Café"), normalize_text("CAFÉ"))
        self.assertEqual(
            normalize_text("Main St", EvaluationConfig(ignore_case=False)), "Main St"
        )
        self.assertEqual(
            normalize_text("Don’t stop! 25-30, (N)", NO_PUNCTUATION),
            "dont stop 25 30 n",
        )
        self.assertEqual(normalize_text("?!.", NO_PUNCTUATION), "")

    def test_edit_distance(self) -> None:
        cases = (
            ("", "", 0),
            ("abc", "", 3),
            ("", "abc", 3),
            ("kitten", "sitting", 3),
            ("stop", "stp", 1),
        )
        for reference, hypothesis, expected in cases:
            with self.subTest(reference=reference, hypothesis=hypothesis):
                self.assertEqual(edit_distance(reference, hypothesis), expected)

    def test_cer_and_wer_known_values(self) -> None:
        self.assertEqual(character_error_rate("STOP", "stop"), 0.0)
        self.assertEqual(character_error_rate("STOP", "ST0P"), 0.25)
        self.assertEqual(word_error_rate("SPEED LIMIT 25", "SPEED LIMIT 26"), 1 / 3)
        self.assertEqual(word_error_rate("MAIN ST", "MAINST"), 1.0)
        self.assertEqual(character_error_rate("A", "ABCD"), 3.0)

    def test_empty_strings(self) -> None:
        for metric in (character_error_rate, word_error_rate):
            with self.subTest(metric=metric.__name__):
                self.assertEqual(metric("", ""), 0.0)
                self.assertEqual(metric(" ", "\n"), 0.0)
                self.assertEqual(metric("STOP", ""), 1.0)
                self.assertIsNone(metric("", "STOP"))
        self.assertTrue(is_exact_match("", " "))
        self.assertFalse(is_exact_match("", "STOP"))

    def test_punctuation_counts_unless_ignored(self) -> None:
        self.assertEqual(character_error_rate("ST.", "ST"), 1 / 3)
        self.assertEqual(word_error_rate("MAIN ST.", "MAIN ST"), 0.5)
        self.assertFalse(is_exact_match("MAIN ST.", "MAIN ST"))

        self.assertEqual(character_error_rate("ST.", "ST", NO_PUNCTUATION), 0.0)
        self.assertEqual(word_error_rate("MAIN ST.", "MAIN ST", NO_PUNCTUATION), 0.0)
        self.assertTrue(is_exact_match("MAIN ST.", "MAIN ST", NO_PUNCTUATION))


class GroundTruthTests(unittest.TestCase):
    def load(self, content: str | bytes) -> GroundTruth:
        data = content.encode("utf-8") if isinstance(content, str) else content
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truth.csv"
            path.write_bytes(data)
            return load_ground_truth(path)

    def test_preserves_text_and_accepts_bom_quotes_and_blank_lines(self) -> None:
        truth = self.load(
            "﻿image_name,ground_truth_text\r\n"
            'a.png,"Main St., EXIT ""4"""\r\n\r\n'
            'b.png,"STOP\nAHEAD"\r\n'
        )

        self.assertEqual(
            truth.entries,
            {"a.png": 'Main St., EXIT "4"', "b.png": "STOP\nAHEAD"},
        )
        self.assertEqual(truth.issues, ())
        self.assertEqual(len(truth.sha256), 64)

    def test_bad_rows_are_excluded_and_reported(self) -> None:
        truth = self.load(
            "image_name,ground_truth_text\n"
            "good.png,STOP\n"
            "blank.png,  \n"
            ",ORPHAN\n"
            "commas.png,A,B\n"
            "short.png\n"
            "conflict.png,ONE\n"
            "conflict.png,TWO\n"
            "same.png,YIELD\n"
            "same.png,YIELD\n"
        )

        self.assertEqual(truth.entries, {"good.png": "STOP", "same.png": "YIELD"})
        self.assertEqual(
            [(issue.line, issue.image_name) for issue in truth.issues],
            [
                (3, "blank.png"),
                (4, ""),
                (5, "commas.png"),
                (6, "short.png"),
                (7, "conflict.png"),
                (8, "conflict.png"),
                (10, "same.png"),
            ],
        )

    def test_unusable_files_raise_clear_errors(self) -> None:
        cases = {
            "empty": b"",
            "wrong header": b"file,text\na.png,STOP\n",
            "not utf-8": "image_name,ground_truth_text\na.png,Café\n".encode(
                "cp1252"
            ),
            "unclosed quote": b'image_name,ground_truth_text\na.png,"STOP\n',
        }
        for name, content in cases.items():
            with self.subTest(name), self.assertRaises(EvaluationError):
                self.load(content)
        with self.assertRaises(EvaluationError):
            load_ground_truth("missing-ground-truth.csv")


def synthetic_truth() -> GroundTruth:
    return GroundTruth(
        {"a.png": "STOP", "b.png": "EXIT 14", "c.png": "YIELD", "d.png": "Main St."}
    )


def synthetic_predictions() -> list[OCRPrediction]:
    """Hand-written OCR output; the expected scores below are computed by hand."""

    return [
        OCRPrediction("a.png", "Stop", "original", "GOOD", 0.95),
        OCRPrediction("b.png", "EXIT 1", "original", "BLURRY", 0.9),
        OCRPrediction("c.png", "", "original", "BLURRY"),
        OCRPrediction("d.png", "", "original", "DARK", error="inference failed"),
        OCRPrediction("a.png", "ST0P", "clahe", "GOOD", 1.0),
        OCRPrediction("b.png", "EXIT 14", "clahe", "BLURRY", 0.4),
    ]


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = evaluate(synthetic_predictions(), synthetic_truth())

    def test_per_image_scores_preserve_original_text(self) -> None:
        samples = {
            (sample.image_name, sample.preprocessing_method): sample
            for sample in self.report.samples
        }

        stop = samples["a.png", "original"]
        self.assertEqual((stop.ground_truth_text, stop.predicted_text), ("STOP", "Stop"))
        self.assertEqual(stop.normalized_prediction, "stop")
        self.assertTrue(stop.exact_match)
        exit_sign = samples["b.png", "original"]
        self.assertEqual((exit_sign.character_errors, exit_sign.word_errors), (1, 1))
        self.assertEqual(exit_sign.wer, 0.5)
        self.assertFalse(exit_sign.exact_match)

    def test_aggregate_counts_failed_and_unreadable_as_missed_text(self) -> None:
        original, clahe = self.report.by_method

        self.assertEqual(self.report.evaluated_images, 4)
        self.assertEqual(self.report.evaluated_predictions, 6)
        self.assertEqual(original.preprocessing_method, "original")
        # Reference lengths 4 + 7 + 5 + 8; errors 0 + 1 + 5 + 8.
        self.assertEqual(original.metrics.cer, 14 / 24)
        # Reference words 1 + 2 + 1 + 2; errors 0 + 1 + 1 + 2.
        self.assertEqual(original.metrics.wer, 4 / 6)
        self.assertAlmostEqual(original.metrics.mean_cer, (0 + 1 / 7 + 1 + 1) / 4)
        self.assertEqual(original.metrics.exact_match_accuracy, 0.25)
        self.assertEqual((original.metrics.failed, original.metrics.unreadable), (1, 1))
        self.assertEqual(clahe.metrics.cer, 1 / 11)

    def test_text_from_a_failed_prediction_is_not_scored(self) -> None:
        report = evaluate(
            [OCRPrediction("a.png", "STOP", error="partial failure")],
            synthetic_truth(),
        )

        self.assertEqual(report.samples[0].status, SampleStatus.FAILED)
        self.assertEqual(report.samples[0].cer, 1.0)
        self.assertFalse(report.samples[0].exact_match)

    def test_quality_groups_are_kept_separate_per_method(self) -> None:
        groups = {
            (group.preprocessing_method, group.quality_label): group.metrics
            for group in self.report.by_quality
        }

        self.assertEqual(
            list(groups),
            [
                ("original", "BLURRY"),
                ("original", "DARK"),
                ("original", "GOOD"),
                ("clahe", "BLURRY"),
                ("clahe", "GOOD"),
            ],
        )
        self.assertEqual(groups["original", "BLURRY"].cer, 6 / 12)
        self.assertEqual(groups["original", "GOOD"].exact_match_accuracy, 1.0)

    def test_preprocessing_comparison_uses_only_paired_images(self) -> None:
        (comparison,) = self.report.comparisons

        self.assertEqual(comparison.paired_images, 2)
        self.assertEqual(comparison.original.cer, 1 / 11)
        self.assertEqual(comparison.processed.cer, 1 / 11)
        self.assertEqual(comparison.cer_change, 0.0)
        self.assertEqual(
            (
                comparison.improved_images,
                comparison.worsened_images,
                comparison.unchanged_images,
            ),
            (1, 1, 0),
        )

    def test_comparison_without_original_has_no_scores(self) -> None:
        report = evaluate(
            [OCRPrediction("a.png", "STOP", "clahe")], synthetic_truth()
        )

        self.assertEqual(report.comparisons[0].paired_images, 0)
        self.assertIsNone(report.comparisons[0].cer_change)

    def test_confidence_distribution_and_its_independence_from_accuracy(self) -> None:
        original, clahe = self.report.confidence

        self.assertEqual((original.count, original.missing), (2, 2))
        self.assertEqual(original.bin_counts, (0, 0, 0, 0, 0, 0, 0, 0, 0, 2))
        self.assertEqual(clahe.bin_counts, (0, 0, 0, 0, 1, 0, 0, 0, 0, 1))
        self.assertAlmostEqual(clahe.mean, 0.7)

        wrong_but_confident = evaluate(
            [OCRPrediction("a.png", "XXXX", confidence=1.0)], synthetic_truth()
        )
        self.assertEqual(wrong_but_confident.by_method[0].metrics.cer, 1.0)

    def test_invalid_confidence_is_counted_as_missing(self) -> None:
        report = evaluate(
            [
                OCRPrediction("a.png", "STOP", confidence=float("nan")),
                OCRPrediction("b.png", "EXIT 14", confidence=1.5),
            ],
            synthetic_truth(),
        )

        distribution = report.confidence[0]
        self.assertEqual((distribution.count, distribution.missing), (0, 2))

    def test_unverified_images_are_listed_but_never_scored(self) -> None:
        report = evaluate(
            [OCRPrediction("unknown.png", "STOP", confidence=0.99)], synthetic_truth()
        )

        self.assertEqual(report.samples, ())
        self.assertEqual(report.by_method, ())
        self.assertEqual(report.predictions_without_ground_truth, ("unknown.png",))
        self.assertEqual(
            report.ground_truth_without_predictions,
            ("a.png", "b.png", "c.png", "d.png"),
        )
        self.assertIn("no accuracy metrics were calculated", format_markdown(report))

    def test_ground_truth_that_normalizes_to_nothing_is_not_scored(self) -> None:
        report = evaluate(
            [OCRPrediction("a.png", "!")], GroundTruth({"a.png": "!!"}), NO_PUNCTUATION
        )

        self.assertEqual(report.samples, ())
        self.assertIn("after normalization", report.ground_truth_issues[0].reason)

    def test_duplicate_predictions_are_rejected(self) -> None:
        with self.assertRaises(EvaluationError):
            evaluate([OCRPrediction("a.png", "STOP")] * 2, synthetic_truth())

    def test_converts_existing_ocr_result_and_quality_label(self) -> None:
        result = parse_paddle_result(
            {"rec_texts": ["EXIT", "14"], "rec_scores": [0.9, 0.7]}, image_name="b.png"
        )

        prediction = OCRPrediction.from_ocr_result(result, ImageQuality.GOOD)

        self.assertEqual(prediction.text, "EXIT 14")
        self.assertEqual(prediction.preprocessing_method, "original")
        self.assertEqual(prediction.quality_label, "GOOD")
        self.assertAlmostEqual(prediction.confidence, 0.8)

    def test_evaluation_does_not_import_the_ocr_library(self) -> None:
        source = Path(__file__).resolve().parents[1] / "src"
        code = (
            f"import sys; sys.path.insert(0, {str(source)!r}); "
            "import roadsign_ocr.evaluation_report; "
            "sys.exit(any(m in sys.modules for m in ('paddle', 'paddleocr', 'paddlex')))"
        )

        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)

    def test_app_config_has_evaluation_defaults(self) -> None:
        self.assertEqual(AppConfig().evaluation, EvaluationConfig())


class ReportTests(unittest.TestCase):
    def test_output_is_independent_of_prediction_order(self) -> None:
        predictions = synthetic_predictions()
        first = evaluate(predictions, synthetic_truth())
        second = evaluate(reversed(predictions), synthetic_truth())

        for formatter in (format_markdown, format_json, format_samples_csv):
            with self.subTest(formatter=formatter.__name__):
                self.assertEqual(formatter(first), formatter(second))

    def test_markdown_contains_required_sections_and_values(self) -> None:
        text = format_markdown(evaluate(synthetic_predictions(), synthetic_truth()))

        self.assertIn("Evaluated images: 4", text)
        self.assertIn("| original | 4 | 58.33% | 66.67% | 25.00% (1/4) |", text)
        self.assertIn("| original | BLURRY | 2 | 50.00% |", text)
        self.assertIn("| clahe | 2 | 9.09% | 9.09% | +0.00 pp |", text)
        self.assertIn("| d.png | original | DARK | FAILED | Main St. |", text)
        self.assertIn("| c.png | original | BLURRY | UNREADABLE | YIELD |", text)
        self.assertIn("It is not accuracy", text)

    def test_markdown_escapes_table_breaking_text(self) -> None:
        text = format_markdown(
            evaluate(
                [OCRPrediction("a.png", "A|B\nC")], GroundTruth({"a.png": "A|B C"})
            )
        )

        self.assertIn("| A\\|B C | A\\|B C | 0.00% |", text)

    def test_json_and_csv_round_trip(self) -> None:
        report = evaluate(synthetic_predictions(), synthetic_truth())

        data = json.loads(format_json(report))
        rows = list(csv.DictReader(io.StringIO(format_samples_csv(report))))

        self.assertEqual(data["evaluated_images"], 4)
        self.assertEqual(data["samples"][0]["status"], "RECOGNIZED")
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1]["status"], "FAILED")
        self.assertEqual(rows[-1]["ground_truth_text"], "Main St.")

    def test_write_report_refuses_to_overwrite_by_default(self) -> None:
        report = evaluate(synthetic_predictions(), synthetic_truth())
        with tempfile.TemporaryDirectory() as directory:
            paths = write_report(report, directory)

            self.assertEqual(
                [path.name for path in paths],
                ["evaluation.md", "evaluation.json", "evaluation_samples.csv"],
            )
            self.assertEqual(
                paths[0].read_text(encoding="utf-8"), format_markdown(report)
            )
            with self.assertRaises(FileExistsError):
                write_report(report, directory)
            write_report(report, directory, overwrite=True)
            with self.assertRaises(ValueError):
                write_report(report, directory, name="../outside")


if __name__ == "__main__":
    unittest.main()
