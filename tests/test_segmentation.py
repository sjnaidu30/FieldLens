import unittest

import numpy as np

from src.fieldlens.recognition.segmentation import segment_digits


class DigitSegmentationTests(unittest.TestCase):
    def test_separates_two_foreground_regions(self) -> None:
        image = np.full((250, 120), 255, dtype=np.uint8)
        image[30:210, 20:45] = 0
        image[30:210, 70:95] = 0

        digits, roi, bounds, y_offset = segment_digits(image)

        self.assertEqual(bounds, [(20, 45), (70, 95)])
        self.assertEqual(len(digits), 2)
        self.assertEqual(roi.shape, (235, 120))
        self.assertEqual(y_offset, 0)

    def test_blank_image_returns_no_regions(self) -> None:
        image = np.full((250, 120), 255, dtype=np.uint8)

        digits, roi, bounds, y_offset = segment_digits(image)

        self.assertEqual(digits, [])
        self.assertEqual(bounds, [])
        self.assertEqual(roi.shape, (235, 120))
        self.assertEqual(y_offset, 0)

    def test_invalid_images_raise_value_error(self) -> None:
        invalid_images = (
            None,
            np.empty((0, 0), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.uint8),
            np.zeros((1, 10), dtype=np.uint8),
        )

        for image in invalid_images:
            with self.subTest(shape=getattr(image, "shape", None)):
                with self.assertRaises(ValueError):
                    segment_digits(image)


if __name__ == "__main__":
    unittest.main()
