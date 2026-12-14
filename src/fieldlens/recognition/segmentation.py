import cv2
import numpy as np


def segment_digits(
    binary_image: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, list[tuple[int, int]], int]:
    """Split a thresholded display image into digit candidates.

    Returns the digit crops, the vertical ROI, each crop's horizontal
    bounds within that ROI, and the ROI's vertical offset.
    """
    if (
        not isinstance(binary_image, np.ndarray)
        or binary_image.ndim != 2
        or 0 in binary_image.shape
    ):
        raise ValueError("Binary image must be a non-empty 2D array")

    height, _ = binary_image.shape
    y1 = 0
    y2 = int(height * 0.94)
    if y2 <= y1:
        raise ValueError("Binary image is too short to segment")
    roi = binary_image[y1:y2, :]
    foreground = roi < 128
    projection = np.sum(foreground, axis=0)
    active_columns = projection > 20
    indices = np.where(active_columns)[0]

    if len(indices) == 0:
        return [], roi, [], y1

    groups: list[tuple[int, int]] = []
    start = previous = indices[0]
    for x in indices[1:]:
        if x - previous > 3:
            groups.append((int(start), int(previous + 1)))
            start = x
        previous = x
    groups.append((int(start), int(previous + 1)))

    merged: list[tuple[int, int]] = []
    for x1, x2 in groups:
        if merged and x1 - merged[-1][1] <= 3:
            merged[-1] = (merged[-1][0], x2)
        else:
            merged.append((x1, x2))

    digits: list[np.ndarray] = []
    digit_bounds: list[tuple[int, int]] = []
    for x1, x2 in merged:
        if x2 - x1 < 8:
            continue

        digit_crop = roi[:, x1:x2]
        _, digit_binary = cv2.threshold(
            digit_crop,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        density = np.count_nonzero(digit_binary) / digit_binary.size
        if density < 0.15:
            print(
                f"[FieldLens] Rejected noise region: "
                f"density={density:.3f}"
            )
            continue

        digits.append(digit_crop)
        digit_bounds.append((x1, x2))

    return digits, roi, digit_bounds, y1
