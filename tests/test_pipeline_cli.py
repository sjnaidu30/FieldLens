import subprocess
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_fieldlens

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


if __name__ == "__main__":
    unittest.main()
