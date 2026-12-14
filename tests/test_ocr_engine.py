import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from roadsign_ocr.config import OCRConfig
from roadsign_ocr.ocr_engine import (
    PaddleOCREngine,
    parse_paddle_result,
)
from roadsign_ocr.preprocessing import PreprocessingMethod, Preprocessor


class OCRResultParsingTests(unittest.TestCase):
    def test_parses_multiple_text_regions_and_polygon_boxes(self) -> None:
        raw_result = {
            "res": {
                "rec_texts": ["STOP", "25"],
                "rec_scores": np.asarray([0.96, 0.88]),
                "rec_polys": np.asarray(
                    [
                        [[1, 2], [30, 2], [30, 18], [1, 18]],
                        [[35, 2], [55, 2], [55, 18], [35, 18]],
                    ],
                    dtype=np.int16,
                ),
            }
        }

        result = parse_paddle_result(
            [raw_result],
            image_name="sign.png",
            processing_time=0.25,
            preprocessing_method="clahe",
        )

        self.assertEqual(result.image_name, "sign.png")
        self.assertEqual(result.ocr_engine, "PaddleOCR")
        self.assertEqual(result.extracted_text, "STOP 25")
        self.assertEqual(len(result.regions), 2)
        self.assertEqual(result.confidence_scores, (0.96, 0.88))
        self.assertEqual(result.bounding_boxes[0][0], (1.0, 2.0))
        self.assertAlmostEqual(result.confidence, 0.92)
        self.assertEqual(result.preprocessing_method, "clahe")

    def test_parses_json_result_object_and_xyxy_boxes(self) -> None:
        result_object = Mock()
        result_object.json = (
            '{"res": {"rec_texts": ["Main St"], "rec_scores": [0.8], '
            '"rec_boxes": [[10, 20, 70, 45]]}}'
        )

        result = parse_paddle_result(result_object)

        self.assertEqual(result.extracted_text, "Main St")
        self.assertEqual(
            result.bounding_boxes,
            (((10.0, 20.0), (70.0, 20.0), (70.0, 45.0), (10.0, 45.0)),),
        )

    def test_empty_ocr_output_is_a_successful_empty_result(self) -> None:
        for raw_result in ([], {"res": {"rec_texts": [], "rec_scores": []}}):
            with self.subTest(raw_result=raw_result):
                result = parse_paddle_result(raw_result, image_name="blank.png")

                self.assertEqual(result.extracted_text, "")
                self.assertEqual(result.regions, ())
                self.assertIsNone(result.confidence)
                self.assertIsNone(result.error_info)

    def test_parses_text_when_confidence_or_box_is_unavailable(self) -> None:
        result = parse_paddle_result(
            {"rec_texts": ["Road"], "rec_scores": [], "rec_polys": []}
        )

        self.assertEqual(result.extracted_text, "Road")
        self.assertEqual(result.regions[0].bounding_box, None)
        self.assertIsNone(result.confidence_scores[0])

    def test_unaligned_detection_polygons_are_not_used_as_text_boxes(self) -> None:
        box = [[1, 1], [9, 1], [9, 5], [1, 5]]

        no_text = parse_paddle_result(
            {"rec_texts": [], "rec_scores": [], "rec_polys": [], "dt_polys": [box]}
        )
        no_box = parse_paddle_result(
            {"rec_texts": ["STOP"], "rec_scores": [0.9], "dt_polys": [box, box]}
        )

        self.assertEqual(no_text.regions, ())
        self.assertEqual(len(no_box.regions), 1)
        self.assertIsNone(no_box.regions[0].bounding_box)

    def test_blank_region_is_kept_but_excluded_from_mean_confidence(self) -> None:
        box = [[1, 1], [9, 1], [9, 5], [1, 5]]

        result = parse_paddle_result(
            {
                "rec_texts": ["STOP", ""],
                "rec_scores": [0.9, 0.0],
                "rec_polys": [box, box],
            }
        )

        self.assertEqual(result.extracted_text, "STOP")
        self.assertEqual(result.confidence_scores, (0.9, 0.0))
        self.assertAlmostEqual(result.confidence, 0.9)


class PaddleOCREngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((32, 48, 3), 127, dtype=np.uint8)

    def test_mocked_inference_initializes_once_and_accepts_preprocessed_input(self) -> None:
        output = [
            {
                "res": {
                    "rec_texts": ["STOP"],
                    "rec_scores": [0.93],
                    "rec_polys": [[[1, 1], [20, 1], [20, 10], [1, 10]]],
                }
            }
        ]
        model = Mock()
        model.predict.return_value = output
        factory = Mock(return_value=model)
        engine = PaddleOCREngine(
            OCRConfig(lang="en", device="cpu"),
            paddle_ocr_factory=factory,
        )
        preprocessed = Preprocessor().apply(
            self.image, PreprocessingMethod.GRAYSCALE
        )

        first = engine.process(
            preprocessed,
            image_name="sign-gray.png",
            preprocessing_method="grayscale",
        )
        second = engine.process(self.image, image_name="sign-original.png")

        self.assertIsNone(first.error_info)
        self.assertEqual(first.extracted_text, "STOP")
        self.assertEqual(first.image_name, "sign-gray.png")
        self.assertEqual(first.preprocessing_method, "grayscale")
        self.assertEqual(first.regions[0].confidence, 0.93)
        self.assertGreaterEqual(first.processing_time, 0)
        factory.assert_called_once_with(
            text_detection_model_name="PP-OCRv6_small_det",
            text_recognition_model_name="PP-OCRv6_small_rec",
            device="cpu",
            engine="paddle",
            enable_mkldnn=False,
            text_det_limit_side_len=960,
            text_det_limit_type="max",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        self.assertEqual(model.predict.call_count, 2)
        self.assertEqual(model.predict.call_args_list[0].args[0].shape, (32, 48, 3))
        self.assertEqual(second.extracted_text, "STOP")

    def test_invalid_images_return_error_without_initializing_model(self) -> None:
        factory = Mock()
        engine = PaddleOCREngine(paddle_ocr_factory=factory)
        invalid_images = (
            None,
            np.empty((0, 10), dtype=np.uint8),
            np.zeros((10, 10), dtype=np.float32),
            np.zeros((10, 10, 2), dtype=np.uint8),
            Path("missing-image.png"),
        )

        for invalid_image in invalid_images:
            with self.subTest(invalid_image=invalid_image):
                result = engine.process(invalid_image)
                self.assertEqual(result.extracted_text, "")
                self.assertIsNotNone(result.error_info)
        factory.assert_not_called()

    def test_model_initialization_error_is_reported_once_and_cached(self) -> None:
        factory = Mock(side_effect=RuntimeError("model setup failed"))
        engine = PaddleOCREngine(paddle_ocr_factory=factory)

        first = engine.process(self.image)
        second = engine.process(self.image)

        self.assertIn("model setup failed", first.error_info)
        self.assertIn("model setup failed", second.error_info)
        self.assertEqual(first.regions, ())
        factory.assert_called_once()

    def test_inference_error_is_reported(self) -> None:
        model = Mock()
        model.predict.side_effect = RuntimeError("inference failed")
        engine = PaddleOCREngine(paddle_ocr_factory=Mock(return_value=model))

        result = engine.process(self.image)

        self.assertIn("inference failed", result.error_info)
        self.assertEqual(result.extracted_text, "")

    def test_inputs_are_copied_and_channel_normalized(self) -> None:
        model = Mock()
        model.predict.return_value = []
        engine = PaddleOCREngine(paddle_ocr_factory=Mock(return_value=model))
        original = self.image.copy()
        rgba = np.dstack((self.image, np.full(self.image.shape[:2], 255, np.uint8)))

        engine.process(rgba)

        self.assertFalse(np.shares_memory(model.predict.call_args.args[0], rgba))
        np.testing.assert_array_equal(rgba[:, :, :3], self.image)
        np.testing.assert_array_equal(self.image, original)
        self.assertEqual(model.predict.call_args.args[0].shape, self.image.shape)

    def test_image_path_is_loaded_with_existing_loader(self) -> None:
        model = Mock()
        model.predict.return_value = []
        engine = PaddleOCREngine(paddle_ocr_factory=Mock(return_value=model))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sign.png"
            cv2.imencode(".png", self.image)[1].tofile(path)

            result = engine.process(path)

        self.assertIsNone(result.error_info)
        self.assertEqual(result.image_name, "sign.png")
        np.testing.assert_array_equal(model.predict.call_args.args[0], self.image)

    def test_unsupported_result_type_is_reported(self) -> None:
        model = Mock()
        model.predict.return_value = [object()]
        engine = PaddleOCREngine(paddle_ocr_factory=Mock(return_value=model))

        result = engine.process(self.image)

        self.assertIn("Unsupported PaddleOCR result type", result.error_info)
        self.assertEqual(result.regions, ())

    def test_model_selection_by_language_or_explicit_names(self) -> None:
        names = {
            "text_detection_model_name": "custom_det",
            "text_recognition_model_name": "custom_rec",
        }
        cases = (
            (OCRConfig(lang="hi"), {"lang": "hi"}),
            (OCRConfig(lang="hi", **names), names),
        )
        for config, expected in cases:
            with self.subTest(config=config):
                factory = Mock()
                factory.return_value.predict.return_value = []

                PaddleOCREngine(config, paddle_ocr_factory=factory).process(self.image)

                selected = {
                    key: value
                    for key, value in factory.call_args.kwargs.items()
                    if key in ("lang", *names)
                }
                self.assertEqual(selected, expected)

    def test_config_rejects_partial_model_names_and_tiny_detection_limit(self) -> None:
        with self.assertRaises(ValueError):
            OCRConfig(text_detection_model_name="custom_det")
        with self.assertRaises(ValueError):
            OCRConfig(text_det_max_side_len=0)

    def test_processing_time_excludes_model_initialization(self) -> None:
        clock = [0.0]

        def advance(seconds: float, value: object) -> object:
            clock[0] += seconds
            return value

        model = Mock()
        model.predict.side_effect = lambda image: advance(2.0, [])
        engine = PaddleOCREngine(
            paddle_ocr_factory=lambda **kwargs: advance(30.0, model)
        )

        with patch(
            "roadsign_ocr.ocr_engine.time.perf_counter", side_effect=lambda: clock[0]
        ):
            first = engine.process(self.image)
            second = engine.process(self.image)

        self.assertAlmostEqual(first.processing_time, 2.0)
        self.assertAlmostEqual(second.processing_time, 2.0)
        self.assertAlmostEqual(engine.initialization_time, 30.0)


if __name__ == "__main__":
    unittest.main()
