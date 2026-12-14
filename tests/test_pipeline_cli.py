import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


if __name__ == "__main__":
    unittest.main()
