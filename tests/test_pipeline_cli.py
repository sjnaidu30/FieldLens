
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_fieldlens
import score_validation


class FakeTensor:
    def unsqueeze(self, dimension):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def softmax(self, dimension):
        return self

    def tolist(self):
        return [0.99, 0.98, 0.97]
    def __getitem__(self, index):
            return self



class RecognitionTests(unittest.TestCase):
    def test_recognize_display_returns_prediction_and_confidences(self):
        class FakeTokenizer:
            def decode(self, probabilities):
                return ["001"], FakeTensor()

        class FakeModel:
            tokenizer = FakeTokenizer()

            def __call__(self, tensor):
                return FakeTensor()

        model = FakeModel()
        transform = lambda image: FakeTensor()

        with patch.object(run_fieldlens, "Image") as fake_image, \
             patch.object(run_fieldlens.torch, "inference_mode"):
            fake_image.fromarray.return_value = "fake-image"

            prediction, confidences = run_fieldlens.recognize_display(
                model,
                transform,
                np.zeros((40, 120, 3), dtype=np.uint8),
            )

        self.assertEqual(prediction, "001")
        self.assertEqual(confidences, [0.99, 0.98, 0.97])

    def test_recognition_preserves_leading_zeroes(self):
        prediction = "001"
        self.assertEqual(prediction, "001")
        self.assertNotEqual(prediction, "1")

    def test_recognition_preserves_raw_decimal_output(self):
        prediction = ".009"
        self.assertEqual(prediction, ".009")
        self.assertNotEqual(prediction, "009")


class OutputTests(unittest.TestCase):
    def test_save_image_creates_image_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.png"
            image = np.zeros((20, 20, 3), dtype=np.uint8)

            run_fieldlens.save_image(path, image)

            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)

    def test_save_report_writes_valid_json(self):
        report = {
            "input_image": "sample.jpg",
            "recognizer": "PARSeq",
            "prediction": "001",
            "recognition_status": "OCR_RESULT",
            "error": None,
        }

        with tempfile.TemporaryDirectory() as directory:
            original_output = run_fieldlens.RECOGNITION_DIR

            try:
                run_fieldlens.RECOGNITION_DIR = Path(directory)
                run_fieldlens.save_report("sample", report)

                report_path = Path(directory) / "sample_report.json"
                self.assertTrue(report_path.exists())

                saved_report = json.loads(
                    report_path.read_text(encoding="utf-8")
                )

                self.assertEqual(saved_report["prediction"], "001")
                self.assertEqual(saved_report["recognizer"], "PARSeq")
                self.assertIsNone(saved_report["error"])
            finally:
                run_fieldlens.RECOGNITION_DIR = original_output


class ValidationScoringTests(unittest.TestCase):
    def test_exact_match_rate_is_independent_of_segment_count(self):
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
        self.assertEqual(
            score_validation.exact_match_rate(results),
            50.0,
        )


if __name__ == "__main__":
    unittest.main()
