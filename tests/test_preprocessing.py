import unittest

import cv2
import numpy as np

from roadsign_ocr.config import PreprocessingConfig
from roadsign_ocr.preprocessing import (
    PreprocessingError,
    PreprocessingMethod,
    Preprocessor,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.preprocessor = Preprocessor()
        self.image = np.full((120, 160, 3), 100, dtype=np.uint8)
        cv2.putText(
            self.image,
            "STOP 25",
            (12, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

    def test_every_method_returns_valid_independent_output(self) -> None:
        for method in PreprocessingMethod:
            with self.subTest(method=method.value):
                result = self.preprocessor.apply(self.image, method)
                self.assertIsInstance(result, np.ndarray)
                self.assertGreater(result.size, 0)
                self.assertIsNot(result, self.image)
                self.assertEqual(result.dtype, np.uint8)

    def test_original_is_equal_but_does_not_alias_input(self) -> None:
        original = self.image.copy()

        result = self.preprocessor.apply(self.image, PreprocessingMethod.ORIGINAL)

        np.testing.assert_array_equal(result, original)
        self.assertFalse(np.shares_memory(result, self.image))
        result[0, 0] = 0
        np.testing.assert_array_equal(self.image, original)

    def test_expected_shapes_for_grayscale_and_threshold_methods(self) -> None:
        grayscale = self.preprocessor.apply(self.image, "grayscale")
        threshold = self.preprocessor.apply(self.image, "adaptive_threshold")

        self.assertEqual(grayscale.shape, self.image.shape[:2])
        self.assertEqual(threshold.shape, self.image.shape[:2])
        self.assertTrue(set(np.unique(threshold)).issubset({0, 255}))

    def test_upscale_only_changes_images_below_configured_size(self) -> None:
        processor = Preprocessor(
            PreprocessingConfig(upscale_trigger_min_dimension=40)
        )
        small = self.image[:30, :35]
        large = self.image.copy()

        upscaled = processor.apply(small, "upscale")
        unchanged = processor.apply(large, "upscale")

        self.assertGreater(upscaled.shape[0], small.shape[0])
        self.assertGreater(upscaled.shape[1], small.shape[1])
        self.assertEqual(unchanged.shape, large.shape)
        np.testing.assert_array_equal(unchanged, large)

    def test_deskew_detects_and_corrects_synthetic_rotation(self) -> None:
        source = np.full((220, 320), 255, dtype=np.uint8)
        for y in (70, 105, 140):
            cv2.line(source, (45, y), (275, y), 0, 4)
        rotation = cv2.getRotationMatrix2D((160, 110), 6.0, 1.0)
        rotated = cv2.warpAffine(
            source, rotation, (320, 220), borderValue=255
        )

        correction = self.preprocessor.estimate_deskew_angle(rotated)
        corrected = self.preprocessor.apply(rotated, "deskew")

        self.assertGreater(correction, 2.0)
        self.assertLess(correction, 10.0)
        self.assertEqual(corrected.shape, rotated.shape)
        self.assertFalse(np.array_equal(corrected, rotated))

    def test_deskew_leaves_unskewed_image_unchanged(self) -> None:
        source = np.full((160, 220), 255, dtype=np.uint8)
        for y in (50, 80, 110):
            cv2.line(source, (25, y), (195, y), 0, 3)

        result = self.preprocessor.apply(source, "deskew")

        np.testing.assert_array_equal(result, source)

    def test_input_is_not_modified_by_any_method(self) -> None:
        original = self.image.copy()

        for method in PreprocessingMethod:
            with self.subTest(method=method.value):
                self.preprocessor.apply(self.image, method)
                np.testing.assert_array_equal(self.image, original)

    def test_supports_uint16_and_single_channel_images(self) -> None:
        uint16_image = np.full((40, 50, 3), 32768, dtype=np.uint16)
        grayscale = np.full((40, 50, 1), 128, dtype=np.uint8)

        converted = self.preprocessor.apply(uint16_image, "grayscale")
        denoised = self.preprocessor.apply(grayscale, "denoise")

        self.assertEqual(converted.dtype, np.uint8)
        self.assertEqual(converted.shape, uint16_image.shape[:2])
        self.assertEqual(denoised.shape, grayscale.shape[:2])

    def test_invalid_images_and_method_names_raise_clear_errors(self) -> None:
        invalid_images = (
            None,
            np.empty((0, 10), dtype=np.uint8),
            np.zeros((10, 10), dtype=np.float32),
            np.zeros((10, 10, 2), dtype=np.uint8),
        )
        for image in invalid_images:
            with self.subTest(image_type=type(image).__name__):
                with self.assertRaises(PreprocessingError):
                    self.preprocessor.apply(image, "original")

        with self.assertRaises(PreprocessingError):
            self.preprocessor.apply(self.image, "not-a-method")

    def test_configuration_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            PreprocessingConfig(adaptive_threshold_block_size=4)
        with self.assertRaises(ValueError):
            PreprocessingConfig(upscale_interpolation="nearest")


if __name__ == "__main__":
    unittest.main()
