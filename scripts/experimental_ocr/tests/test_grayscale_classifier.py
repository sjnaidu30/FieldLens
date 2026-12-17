"""Tests for grayscale-aware experimental digit classification."""

from dataclasses import replace
import unittest

import cv2
import numpy as np

from scripts.experimental_ocr.geometry_classifier import classify_candidate
from scripts.experimental_ocr.grayscale_classifier import (
    classify_candidate_with_grayscale,
    classify_grayscale_template,
    measure_grayscale_segments,
)


SEGMENT_COORDS = {
    "a": (14, 8, 46, 16),
    "b": (42, 12, 50, 42),
    "c": (42, 48, 50, 78),
    "d": (14, 74, 46, 82),
    "e": (10, 48, 18, 78),
    "f": (10, 12, 18, 42),
    "g": (14, 41, 46, 49),
}
SEGMENTS_FOR_DIGIT = {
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


def draw_digit(digit: str) -> np.ndarray:
    image = np.zeros((90, 60), dtype=np.uint8)
    for name in SEGMENTS_FOR_DIGIT[digit]:
        x1, y1, x2, y2 = SEGMENT_COORDS[name]
        cv2.rectangle(image, (x1, y1), (x2, y2), 255, thickness=-1)
    return image


def grayscale_digit(foreground: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(foreground.shape, dtype=np.float32)
    background = 190.0 + 0.18 * xx + 0.12 * yy
    stroke = 38.0 + 0.12 * xx + 0.08 * yy
    return np.where(foreground > 0, stroke, background).astype(np.uint8)


class GrayscaleClassifierUnitTests(unittest.TestCase):
    def test_non_one_templates_use_active_and_inactive_grayscale_evidence(self) -> None:
        for digit in "023456789":
            with self.subTest(digit=digit):
                foreground = draw_digit(digit)
                result = classify_grayscale_template(
                    foreground,
                    grayscale_digit(foreground),
                )
                self.assertEqual(result.digit, digit)
                self.assertEqual(set(result.segment_evidence), set("abcdefg"))

    def test_one_is_rejected_without_geometry_specific_support(self) -> None:
        foreground = draw_digit("1")
        result = classify_grayscale_template(
            foreground,
            grayscale_digit(foreground),
        )

        self.assertIsNone(result.digit)
        self.assertTrue(result.rejection_reason)

    def test_local_contrast_separates_zero_from_eight(self) -> None:
        zero = draw_digit("0")
        eight = draw_digit("8")

        zero_evidence = measure_grayscale_segments(zero, grayscale_digit(zero))
        eight_evidence = measure_grayscale_segments(eight, grayscale_digit(eight))

        self.assertLess(zero_evidence["g"], 0.5)
        self.assertGreater(eight_evidence["g"], 0.5)
        self.assertEqual(
            classify_grayscale_template(zero, grayscale_digit(zero)).digit,
            "0",
        )
        self.assertEqual(
            classify_grayscale_template(eight, grayscale_digit(eight)).digit,
            "8",
        )

    def test_flat_grayscale_is_rejected(self) -> None:
        foreground = draw_digit("3")
        result = classify_grayscale_template(
            foreground,
            np.full(foreground.shape, 128, dtype=np.uint8),
        )

        self.assertIsNone(result.digit)
        self.assertIn("contrast", result.rejection_reason.lower())

    def test_narrow_one_keeps_geometry_decision(self) -> None:
        foreground = np.zeros((96, 14), dtype=np.uint8)
        foreground[6:45, 5:9] = 255
        foreground[50:90, 5:9] = 255
        geometry = classify_candidate(foreground)
        conflicting_gray = np.full(foreground.shape, 220, dtype=np.uint8)
        conflicting_gray[20:26, 2:12] = 25
        conflicting_gray[70:76, 2:12] = 25

        result = classify_candidate_with_grayscale(
            foreground,
            conflicting_gray,
            geometry,
        )

        self.assertEqual(result.digit, "1")
        self.assertIs(result, geometry)

    def test_confident_grayscale_five_resolves_wide_geometry_abstention(self) -> None:
        foreground = draw_digit("5")
        geometry = replace(
            classify_candidate(foreground),
            digit=None,
            rejection_reason="Ambiguous between digit templates.",
        )

        result = classify_candidate_with_grayscale(
            foreground,
            grayscale_digit(foreground),
            geometry,
        )

        self.assertEqual(result.digit, "5")
        self.assertEqual(result.decision_source, "grayscale_segment_evidence")

    def test_ambiguous_or_non_five_evidence_preserves_geometry_abstention(self) -> None:
        foreground = draw_digit("5")
        geometry = replace(
            classify_candidate(foreground),
            digit=None,
            rejection_reason="Ambiguous between digit templates.",
        )

        for grayscale in (
            np.full(foreground.shape, 128, dtype=np.uint8),
            grayscale_digit(draw_digit("3")),
        ):
            with self.subTest(grayscale_range=int(np.ptp(grayscale))):
                result = classify_candidate_with_grayscale(
                    foreground,
                    grayscale,
                    geometry,
                )
                self.assertIs(result, geometry)

    def test_non_vertical_one_geometry_decision_is_unchanged(self) -> None:
        foreground = draw_digit("0")
        geometry = classify_candidate(foreground)
        conflicting_gray = grayscale_digit(draw_digit("8"))

        result = classify_candidate_with_grayscale(
            foreground,
            conflicting_gray,
            geometry,
        )

        self.assertEqual(result.digit, "0")
        self.assertIs(result, geometry)


if __name__ == "__main__":
    unittest.main()
