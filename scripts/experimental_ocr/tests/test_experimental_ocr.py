import unittest

import cv2
import numpy as np

from scripts.experimental_ocr.decimal_detection import detect_decimal_point
from scripts.experimental_ocr.evaluate import exact_reading, failure_stage, parse_reading
from scripts.experimental_ocr.preprocessing import (
    background_normalized_adaptive_threshold,
    prepare_display,
)
from scripts.experimental_ocr.recognition import classify_candidate, normalize_candidate
from scripts.experimental_ocr.segmentation import DigitCandidate, segment_candidates


SEGMENT_COORDS = {
    "a": (14, 8, 46, 16),
    "b": (42, 12, 50, 42),
    "c": (42, 48, 50, 78),
    "d": (14, 74, 46, 82),
    "e": (10, 48, 18, 78),
    "f": (10, 12, 18, 42),
    "g": (14, 41, 46, 49),
}
DIGIT_SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
}


def draw_digit(canvas: np.ndarray, digit: str, x_offset: int, y_offset: int = 0) -> None:
    for segment in DIGIT_SEGMENTS[digit]:
        x1, y1, x2, y2 = SEGMENT_COORDS[segment]
        cv2.rectangle(
            canvas,
            (x_offset + x1, y_offset + y1),
            (x_offset + x2, y_offset + y2),
            255,
            thickness=-1,
        )


class ExperimentalOcrTests(unittest.TestCase):
    def test_reading_comparison_preserves_leading_zero_and_decimal_position(self) -> None:
        self.assertEqual(parse_reading("02.8"), ("028", 2))
        self.assertTrue(exact_reading("02.8", "02.8"))
        self.assertFalse(exact_reading("02.8", "028"))
        self.assertFalse(exact_reading("000", "00"))

    def test_failure_stages_prioritize_detection_then_candidate_count(self) -> None:
        self.assertEqual(failure_stage("NO_DISPLAY", 0, "000", None), "DETECTION_FAILURE")
        self.assertEqual(failure_stage("OCR_PARTIAL", 2, "000", None), "SEGMENTATION_FAILURE")
        self.assertEqual(failure_stage("OCR_PARTIAL", 3, "000", None), "DIGIT_DECODING_FAILURE")
        self.assertEqual(failure_stage("OCR_RESULT", 3, "000", "000"), "CORRECT_READING")

    def test_preprocessing_selects_dark_foreground_and_adaptive_threshold(self) -> None:
        image = np.full((100, 190, 3), 220, dtype=np.uint8)
        mask = np.zeros((100, 190), dtype=np.uint8)
        draw_digit(mask, "8", 35, 8)
        image[mask > 0] = (35, 35, 35)

        prepared = prepare_display(image)

        self.assertEqual(prepared.foreground.shape, image.shape[:2])
        self.assertEqual(prepared.polarity, "dark_on_light")
        self.assertGreater(prepared.foreground_ratio, 0.01)
        self.assertLess(prepared.foreground_ratio, 0.5)
        self.assertGreaterEqual(prepared.adaptive_block_size, 7)
        self.assertEqual(prepared.adaptive_block_size % 2, 1)

    def test_background_normalized_threshold_preserves_thin_dark_strokes(self) -> None:
        gray = np.full((120, 190), 210, dtype=np.uint8)
        gray[:, 95:] = np.linspace(210, 165, gray.shape[0], dtype=np.uint8)[:, None]
        cv2.rectangle(gray, (45, 28), (48, 91), 35, thickness=-1)
        cv2.rectangle(gray, (120, 28), (123, 91), 35, thickness=-1)

        binary = background_normalized_adaptive_threshold(gray)

        self.assertEqual(binary.shape, gray.shape)
        self.assertTrue(np.all(binary[40:80, 46:48] < 128))
        self.assertTrue(np.all(binary[40:80, 121:123] < 128))
        self.assertGreater(binary[10, 10], 128)

    def test_background_normalized_threshold_rejects_invalid_input(self) -> None:
        for image in (
            np.empty((0, 0), dtype=np.uint8),
            np.zeros((2, 8), dtype=np.uint8),
            np.zeros((20, 20, 3), dtype=np.uint8),
        ):
            with self.subTest(shape=image.shape):
                with self.assertRaises(ValueError):
                    background_normalized_adaptive_threshold(image)

    def test_segmentation_handles_unequal_spacing_and_small_specks(self) -> None:
        foreground = np.zeros((110, 260), dtype=np.uint8)
        draw_digit(foreground, "0", 8, 8)
        draw_digit(foreground, "1", 98, 8)
        draw_digit(foreground, "8", 190, 8)
        foreground[3, 150] = 255

        result = segment_candidates(foreground)

        self.assertEqual(len(result.candidates), 3)
        self.assertEqual([item.index for item in result.candidates], [1, 2, 3])
        self.assertGreaterEqual(result.gap_tolerance, 1)
        self.assertTrue(result.rejected_regions)

    def test_normalization_preserves_narrow_geometry(self) -> None:
        narrow = np.zeros((90, 12), dtype=np.uint8)
        cv2.rectangle(narrow, (3, 4), (8, 85), 255, -1)

        normalized, content_box, source_ratio = normalize_candidate(narrow)
        left, top, right, bottom = content_box
        normalized_ratio = (right - left) / float(bottom - top)

        self.assertAlmostEqual(source_ratio, 6 / 82, places=2)
        self.assertAlmostEqual(normalized_ratio, source_ratio, delta=0.06)
        self.assertEqual(normalized.shape, (180, 128))

    def test_classifier_decodes_narrow_one_from_segment_evidence(self) -> None:
        narrow = np.zeros((90, 12), dtype=np.uint8)
        cv2.rectangle(narrow, (3, 5), (8, 43), 255, -1)
        cv2.rectangle(narrow, (3, 47), (8, 84), 255, -1)

        result = classify_candidate(narrow)

        self.assertEqual(result.digit, "1")
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertIn("b", result.segment_occupancy)
        self.assertIn("c", result.segment_occupancy)
        self.assertEqual(result.activation_pattern, "geometry:vertical-one")

    def test_blank_candidate_is_not_forced_to_a_digit(self) -> None:
        foreground = np.zeros((70, 50), dtype=np.uint8)
        foreground[30:34, 20:24] = 255

        result = classify_candidate(foreground)

        self.assertIsNone(result.digit)
        self.assertTrue(result.rejection_reason)

    def test_decimal_detection_is_separate_from_digit_segmentation(self) -> None:
        foreground = np.zeros((110, 180), dtype=np.uint8)
        draw_digit(foreground, "0", 8, 8)
        draw_digit(foreground, "8", 68, 8)
        draw_digit(foreground, "1", 128, 8)
        cv2.circle(foreground, (120, 94), 3, 255, thickness=-1)
        candidates = [
            DigitCandidate(i, (x, 8, x + width, 90), foreground[8:90, x:x + width], 0.5, 0.2, 1, 0.8, False)
            for i, x, width in ((1, 8, 52), (2, 68, 52), (3, 128, 18))
        ]

        result = detect_decimal_point(foreground, candidates, (0, 8, 180, 90))

        self.assertEqual(result.status, "DETECTED")
        self.assertEqual(result.position, 2)


if __name__ == "__main__":
    unittest.main()
