import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_fieldlens
import score_validation

PIPELINE = PROJECT_ROOT / "scripts" / "run_fieldlens.py"
VALIDATION_IMAGES = PROJECT_ROOT / "dataset" / "images" / "val"


class PipelineCliTests(unittest.TestCase):
    def run_pipeline(self, image_name: str) -> str:
        result = subprocess.run(
            [
                sys.executable,
                str(PIPELINE),
                str(VALIDATION_IMAGES / image_name),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout

    def test_16593_reconstructs_known_reading(self) -> None:
        output = self.run_pipeline("16593.jpg")
        self.assertIn("Recognized reading: 08.1", output)

    def test_en2_reconstructs_known_reading(self) -> None:
        output = self.run_pipeline("EN (2).jpg")
        self.assertIn("Recognized reading: 007", output)


class DigitDecoderTests(unittest.TestCase):
    def make_digit_image(self, segments: frozenset[str]) -> np.ndarray:
        image = np.full((240, 120), 255, dtype=np.uint8)
        for name in segments:
            x1, y1, x2, y2 = run_fieldlens.SEGMENTS[name]
            cv2.rectangle(
                image,
                (
                    int(x1 * image.shape[1]),
                    int(y1 * image.shape[0]),
                ),
                (
                    int(x2 * image.shape[1]),
                    int(y2 * image.shape[0]),
                ),
                0,
                thickness=-1,
            )
        return image

    def test_all_exact_digit_patterns(self) -> None:
        for digit in "0123456789":
            pattern = next(
                pattern
                for pattern, mapped_digit in run_fieldlens.DIGIT_MAP.items()
                if mapped_digit == digit
            )
            with self.subTest(digit=digit):
                decoded, _ = run_fieldlens.decode_digit(
                    self.make_digit_image(pattern)
                )
                self.assertEqual(decoded, digit)

    def test_unknown_pattern_returns_question_mark(self) -> None:
        image = np.full((240, 120), 255, dtype=np.uint8)
        decoded, _ = run_fieldlens.decode_digit(image)
        self.assertEqual(decoded, "?")

    def test_empty_digit_input_returns_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_fieldlens.decode_digit(np.empty((0, 0), dtype=np.uint8))

    def test_rejected_region_does_not_shift_decimal_bounds(self) -> None:
        digits = [
            np.zeros((20, 4), dtype=np.uint8),
            np.zeros((20, 20), dtype=np.uint8),
            np.zeros((20, 20), dtype=np.uint8),
        ]
        bounds = [(0, 5), (10, 30), (40, 60)]
        decimal_candidates = [
            {"component": 1, "center_x": 27, "center_y": 80}
        ]
        with patch.object(
            run_fieldlens,
            "decode_digit",
            side_effect=[("?", {}), ("0", {}), ("7", {})],
        ):
            reading, recognized_bounds = run_fieldlens.decode_digit_regions(
                digits,
                bounds,
            )

        result = run_fieldlens.insert_decimal_point(
            reading,
            recognized_bounds,
            decimal_candidates,
            roi_height=100,
            roi_y_offset=0,
        )

        self.assertEqual(reading, "07")
        self.assertEqual(recognized_bounds, [(10, 30), (40, 60)])
        self.assertEqual(result, "0.7")

    def test_mismatched_digit_bounds_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_fieldlens.decode_digit_regions(
                [np.zeros((20, 20), dtype=np.uint8)],
                [],
            )

    def test_only_rejected_regions_produce_no_reading_or_bounds(self) -> None:
        digit = np.zeros((20, 4), dtype=np.uint8)
        with patch.object(
            run_fieldlens,
            "decode_digit",
            return_value=("?", {}),
        ):
            reading, recognized_bounds = run_fieldlens.decode_digit_regions(
                [digit],
                [(0, 5)],
            )

        self.assertEqual(reading, "")
        self.assertEqual(recognized_bounds, [])


class ValidationScoringTests(unittest.TestCase):
    def test_exact_match_rate_is_independent_of_segment_count(self) -> None:
        results = pd.DataFrame(
            [
                {
                    "status": "OCR_RESULT",
                    "digit_count": "4",
                    "prediction": "007",
                    "actual_reading": "007",
                },
                {
                    "status": "OCR_RESULT",
                    "digit_count": "3",
                    "prediction": "008",
                    "actual_reading": "007",
                },
            ]
        )

        self.assertEqual(
            score_validation.failure_stage(results.iloc[0]),
            "segmentation",
        )
        self.assertEqual(score_validation.exact_match_rate(results), 50.0)


if __name__ == "__main__":
    unittest.main()
