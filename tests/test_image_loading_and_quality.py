import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from roadsign_ocr.config import QualityThresholds
from roadsign_ocr.image_loader import ImageLoadError, load_image
from roadsign_ocr.quality_analyzer import ImageQuality, QualityAnalyzer


class ImageLoadingTests(unittest.TestCase):
    def test_loads_image_from_unicode_path(self) -> None:
        image = np.full((80, 120, 3), 180, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "road-sign-你好.png"
            success, encoded = cv2.imencode(".png", image)
            self.assertTrue(success)
            encoded.tofile(path)

            loaded = load_image(path)

        self.assertEqual(loaded.shape, image.shape)
        np.testing.assert_array_equal(loaded, image)

    def test_rejects_unsupported_and_mislabelled_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            unsupported = Path(directory) / "notes.txt"
            unsupported.write_text("not an image", encoding="utf-8")
            mislabeled = Path(directory) / "image.png"
            mislabeled.write_bytes(b"not a PNG")

            with self.assertRaises(ImageLoadError):
                load_image(unsupported)
            with self.assertRaises(ImageLoadError):
                load_image(mislabeled)

    def test_rejects_corrupted_image_with_valid_signature(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"broken")

            with self.assertRaises(ImageLoadError):
                load_image(path)


class QualityAnalysisTests(unittest.TestCase):
    def test_reports_dimensions_and_metrics(self) -> None:
        image = np.zeros((100, 120), dtype=np.uint8)
        image[:, 60:] = 255

        report = QualityAnalyzer().analyze(image)

        self.assertEqual((report.width, report.height), (120, 100))
        self.assertIsNotNone(report.brightness)
        self.assertIsNotNone(report.contrast)
        self.assertIsNotNone(report.blur_score)

    def test_classifies_dark_and_low_resolution_images(self) -> None:
        analyzer = QualityAnalyzer()

        dark = analyzer.analyze(np.zeros((100, 100), dtype=np.uint8))
        small = analyzer.analyze(np.full((32, 48), 128, dtype=np.uint8))

        self.assertEqual(dark.image_quality, ImageQuality.DARK)
        self.assertEqual(small.image_quality, ImageQuality.LOW_RESOLUTION)

    def test_thresholds_are_configurable(self) -> None:
        thresholds = QualityThresholds(
            min_width=10,
            min_height=10,
            dark_brightness=0,
            blurry_laplacian_variance=0,
            good_laplacian_variance=0,
            good_brightness=0,
            low_contrast_stddev=0,
            good_contrast_stddev=0,
        )
        report = QualityAnalyzer(thresholds).analyze(
            np.full((20, 20), 128, dtype=np.uint8)
        )

        self.assertEqual(report.image_quality, ImageQuality.GOOD)

    def test_classifies_blurry_moderate_and_good_images(self) -> None:
        checkerboard = np.indices((128, 128)).sum(axis=0) % 2
        sharp = (checkerboard * 255).astype(np.uint8)
        uniform = np.full((128, 128), 128, dtype=np.uint8)
        moderate_thresholds = QualityThresholds(
            blurry_laplacian_variance=0,
            good_laplacian_variance=1,
            low_contrast_stddev=0,
            good_contrast_stddev=1,
        )

        self.assertEqual(
            QualityAnalyzer().analyze(uniform).image_quality,
            ImageQuality.BLURRY,
        )
        self.assertEqual(
            QualityAnalyzer(moderate_thresholds).analyze(uniform).image_quality,
            ImageQuality.MODERATE,
        )
        self.assertEqual(
            QualityAnalyzer().analyze(sharp).image_quality,
            ImageQuality.GOOD,
        )

    def test_marks_invalid_array_or_file_as_invalid(self) -> None:
        analyzer = QualityAnalyzer()
        invalid_array = analyzer.analyze(None)
        with tempfile.TemporaryDirectory() as directory:
            invalid_file = analyzer.analyze_file(Path(directory) / "missing.jpg")

        self.assertEqual(invalid_array.image_quality, ImageQuality.INVALID)
        self.assertEqual(invalid_file.image_quality, ImageQuality.INVALID)
        self.assertIsNotNone(invalid_file.error)


if __name__ == "__main__":
    unittest.main()
