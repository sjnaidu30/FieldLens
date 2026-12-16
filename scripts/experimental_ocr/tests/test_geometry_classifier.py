"""Unit and candidate-regression tests for the geometry-aware classifier."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experimental_ocr.geometry_classifier import (
    GeometryClassification,
    classify_candidate,
    classify_candidates,
    reconcile_boundary_decision,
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


def narrow_one(width: int = 12) -> np.ndarray:
    image = np.zeros((96, width), dtype=np.uint8)
    stroke = max(3, width // 2)
    left = (width - stroke) // 2
    cv2.rectangle(image, (left, 6), (left + stroke - 1, 44), 255, thickness=-1)
    cv2.rectangle(image, (left, 50), (left + stroke - 1, 89), 255, thickness=-1)
    return image


class GeometryClassifierTests(unittest.TestCase):
    def test_all_ten_clean_segment_patterns_are_recognized(self) -> None:
        for digit in "0123456789":
            with self.subTest(digit=digit):
                self.assertEqual(classify_candidate(draw_digit(digit)).digit, digit)

    def test_zero_and_eight_are_separated_by_center_stroke_evidence(self) -> None:
        self.assertEqual(classify_candidate(draw_digit("0")).digit, "0")
        self.assertEqual(classify_candidate(draw_digit("8")).digit, "8")

    def test_all_segments_active_decodes_as_eight(self) -> None:
        result = classify_candidate(draw_digit("8"))
        self.assertEqual(result.digit, "8")
        self.assertIn("g", result.segment_evidence)

    def test_narrow_one_uses_multiple_shape_and_stroke_cues(self) -> None:
        for width in (10, 14, 18):
            with self.subTest(width=width):
                result = classify_candidate(narrow_one(width))
                self.assertEqual(result.digit, "1")
                self.assertGreater(result.vertical_one_score, 0.66)

    def test_missing_middle_segment_is_not_mistaken_for_eight(self) -> None:
        image = draw_digit("8")
        cv2.rectangle(image, (14, 41), (46, 49), 0, thickness=-1)
        self.assertEqual(classify_candidate(image).digit, "0")

    def test_weak_middle_stroke_is_rejected_as_ambiguous(self) -> None:
        image = draw_digit("0")
        cv2.rectangle(image, (20, 42), (40, 48), 255, thickness=-1)
        cv2.rectangle(image, (20, 42), (29, 48), 0, thickness=-1)
        result = classify_candidate(image)
        self.assertIsNone(result.digit)
        self.assertTrue(result.rejection_reason)

    def test_sparse_noise_is_not_forced_to_a_digit(self) -> None:
        image = np.zeros((90, 60), dtype=np.uint8)
        image[12:15, 20:24] = 255
        image[50:52, 38:41] = 255
        result = classify_candidate(image)
        self.assertIsNone(result.digit)
        self.assertTrue(result.rejection_reason)

    def test_small_noise_specks_do_not_change_a_zero(self) -> None:
        image = draw_digit("0")
        image[2:4, 53:55] = 255
        image[85:87, 2:4] = 255
        self.assertEqual(classify_candidate(image).digit, "0")

    def test_invalid_empty_and_nonfinite_masks_raise_value_error(self) -> None:
        for image in (
            np.empty((0, 0), dtype=np.uint8),
            np.zeros((30, 20), dtype=np.uint8),
            np.full((30, 20), np.nan, dtype=np.float32),
        ):
            with self.subTest(shape=image.shape):
                with self.assertRaises(ValueError):
                    classify_candidate(image)

    def test_short_fragment_is_rejected_relative_to_candidate_group(self) -> None:
        digit = draw_digit("0")
        fragment = np.zeros((30, 12), dtype=np.uint8)
        fragment[4:26, 5:8] = 255
        results = classify_candidates([digit, fragment, draw_digit("8")])
        self.assertIsNone(results[1].digit)
        self.assertIn("too short", results[1].rejection_reason)

    def test_boundary_disagreement_uses_existing_production_decision(self) -> None:
        geometry = GeometryClassification(
            "3", 0.66, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0, "e": 0.0, "f": 0.0, "g": 1.0},
            "abcdg", 0.0, 0.13, 0.62, 0.5, "",
        )
        result = reconcile_boundary_decision(geometry, "0", True)

        self.assertEqual(result.digit, "0")
        self.assertEqual(result.decision_source, "production_boundary_fallback")

    def test_unconfirmed_boundary_decision_is_rejected(self) -> None:
        geometry = GeometryClassification(
            "1", 0.90, {}, "geometry:vertical-one", 0.0, 1.0, 0.11, 0.90, "",
        )
        result = reconcile_boundary_decision(geometry, "?", True)

        self.assertIsNone(result.digit)
        self.assertEqual(result.decision_source, "rejected_boundary_disagreement")
        self.assertTrue(result.rejection_reason)

    def test_boundary_reconciliation_does_not_change_interior_candidates(self) -> None:
        geometry = GeometryClassification(
            "0", 1.0, {}, "abcdef", 0.0, 0.2, 0.5, 0.5, "",
        )

        result = reconcile_boundary_decision(geometry, "8", False)

        self.assertIs(result, geometry)


class BenchmarkDisagreementRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from ultralytics import YOLO

        from scripts.experimental_ocr.evaluate_geometry_classifier import MODEL_PATH

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing regression model: {MODEL_PATH}")
        cls.model = YOLO(str(MODEL_PATH))

    def test_all_four_disagreement_images(self) -> None:
        from scripts.experimental_ocr.evaluate_geometry_classifier import (
            _classify_with_both,
        )

        expected = {
            "1000500639.jpg": ("08", "001"),
            "NE-B-63956.jpeg": ("???", "000"),
            "EN (2).jpg": ("007", "007"),
            "IMG-20260603-WA0022.jpg": ("000", "000"),
        }
        for image, (production, experimental) in expected.items():
            with self.subTest(image=image):
                result = _classify_with_both(self.model, {"image": image})
                self.assertEqual(result["production_prediction"], production)
                self.assertEqual(result["experimental_prediction"], experimental)

    def test_default_preprocessing_preserves_all_seven_checkpoint_readings(self) -> None:
        import csv

        from scripts.experimental_ocr.evaluate_geometry_classifier import (
            _classify_with_both,
        )

        checkpoint_path = (
            Path(__file__).resolve().parents[1]
            / "evaluation_outputs"
            / "geometry_boundary_fix_run_1"
            / "per_image_comparison.csv"
        )
        with checkpoint_path.open(
            newline="",
            encoding="utf-8-sig",
        ) as source:
            checkpoint_rows = [
                row for row in csv.DictReader(source)
                if row["experimental_exact"] == "YES"
            ]
        self.assertEqual(len(checkpoint_rows), 7)

        for row in checkpoint_rows:
            with self.subTest(image=row["image"]):
                result = _classify_with_both(
                    self.model,
                    {"image": row["image"]},
                )
                self.assertEqual(
                    result["experimental_prediction"],
                    row["experimental_prediction"],
                )

    def test_grayscale_variant_corrects_the_003_candidate(self) -> None:
        import json

        from scripts.experimental_ocr.evaluate_geometry_classifier import (
            _classify_with_both,
        )

        result = _classify_with_both(
            self.model,
            {"image": "IMG-20260705-WA0052.jpg"},
            classifier_variant="grayscale",
        )

        self.assertEqual(result["experimental_prediction"], "003")
        diagnostics = json.loads(result["candidate_diagnostics"])
        self.assertEqual(diagnostics[2]["decision_source"], "grayscale_segment_evidence")
        self.assertGreater(diagnostics[2]["segment_evidence"]["g"], 0.5)

    def test_grayscale_variant_preserves_zero_eight_failures(self) -> None:
        import csv

        from scripts.experimental_ocr.evaluate_geometry_classifier import (
            _classify_with_both,
        )

        checkpoint_path = (
            Path(__file__).resolve().parents[1]
            / "evaluation_outputs"
            / "geometry_boundary_fix_run_1"
            / "per_image_comparison.csv"
        )
        with checkpoint_path.open(newline="", encoding="utf-8-sig") as source:
            checkpoint_rows = {
                row["image"]: row
                for row in csv.DictReader(source)
            }

        for image in (
            "03_07_2026_04_09_40_PM.jpg",
            "NE-B-55547.jpg",
            "NE-B3.jpg",
        ):
            with self.subTest(image=image):
                result = _classify_with_both(
                    self.model,
                    {"image": image},
                    classifier_variant="grayscale",
                )
                self.assertEqual(
                    result["experimental_prediction"],
                    checkpoint_rows[image]["experimental_prediction"],
                )

    def test_grayscale_variant_resolves_the_ambiguous_five_candidate(self) -> None:
        import json

        from scripts.experimental_ocr.evaluate_geometry_classifier import (
            _classify_with_both,
        )

        result = _classify_with_both(
            self.model,
            {"image": "IMG-20260607-WA0047.jpg"},
            classifier_variant="grayscale",
        )

        self.assertEqual(result["experimental_prediction"], "005")
        diagnostics = json.loads(result["candidate_diagnostics"])
        self.assertEqual(
            diagnostics[2]["decision_source"],
            "grayscale_segment_evidence",
        )
        self.assertEqual(diagnostics[2]["digit"], "5")
        self.assertLess(diagnostics[2]["best_template_cost"], 0.42)
        self.assertGreaterEqual(diagnostics[2]["template_margin"], 0.05)

    def test_grayscale_variant_preserves_all_eight_checkpoint_readings(self) -> None:
        import csv

        from scripts.experimental_ocr.evaluate_geometry_classifier import (
            _classify_with_both,
        )

        checkpoint_path = (
            Path(__file__).resolve().parents[1]
            / "evaluation_outputs"
            / "grayscale_aware_run_1"
            / "per_image_comparison.csv"
        )
        with checkpoint_path.open(newline="", encoding="utf-8-sig") as source:
            checkpoint_rows = [
                row for row in csv.DictReader(source)
                if row["experimental_exact"] == "YES"
            ]
        self.assertEqual(len(checkpoint_rows), 8)

        for row in checkpoint_rows:
            with self.subTest(image=row["image"]):
                result = _classify_with_both(
                    self.model,
                    {"image": row["image"]},
                    classifier_variant="grayscale",
                )
                self.assertEqual(
                    result["experimental_prediction"],
                    row["experimental_prediction"],
                )


if __name__ == "__main__":
    unittest.main()
