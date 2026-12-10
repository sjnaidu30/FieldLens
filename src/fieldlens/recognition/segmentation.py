import cv2

import numpy as np


def segment_digits(binary_image):

    """

    Segment individual digit regions from a preprocessed display image.

    Returns:

        digits: List of digit image crops.

        roi: Cropped display region used for segmentation.

        digit_bounds: Original horizontal coordinates of each digit.

        y1: Vertical offset of the ROI within the input image.

    """

    height, width = binary_image.shape

    # Remove the outer top and bottom border.

    y1 = int(height * 0.12)

    y2 = int(height * 0.94)

    roi = binary_image[y1:y2, :]

    # Treat dark pixels as foreground.

    binary = roi < 128

    # Vertical projection: count foreground pixels per column.

    projection = np.sum(binary, axis=0)

    threshold = max(2, int(roi.shape[0] * 0.04))

    active_columns = projection > threshold

    indices = np.where(active_columns)[0]

    if len(indices) == 0:

        return [], roi, [], y1

    # Find continuous groups of active columns.

    groups = []

    start = previous = indices[0]

    for x in indices[1:]:

        if x - previous > 3:

            groups.append((start, previous + 1))

            start = x

        previous = x

    groups.append((start, previous + 1))

    # Merge nearby groups.

    merged = []

    for x1, x2 in groups:

        if merged and x1 - merged[-1][1] <= 3:

            merged[-1] = (merged[-1][0], x2)

        else:

            merged.append((x1, x2))

    # Filter narrow regions and low-density noise.

    digits = []

    digit_bounds = []

    for x1, x2 in merged:

        if x2 - x1 < 8:

            continue

        digit_crop = roi[:, x1:x2]

        _, digit_binary = cv2.threshold(

            digit_crop,

            0,

            255,

            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU

        )

        density = (

            np.count_nonzero(digit_binary) / digit_binary.size

        )

        if density < 0.15:

            print(

                f"[FieldLens] Rejected noise region: "

                f"density={density:.3f}"

            )

            continue

        digits.append(digit_crop)

        digit_bounds.append((x1, x2))

    return digits, roi, digit_bounds, y1
 