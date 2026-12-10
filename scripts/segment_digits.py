
from pathlib import Path

import argparse

import cv2

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT = ROOT / "results" / "segmented_digits"


def segment_digits(image_path: Path, output_dir: Path) -> None:

    """Segment individual digit regions using vertical projection."""

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:

        raise FileNotFoundError(f"Cannot read image: {image_path}")

    height, width = image.shape

    # Remove outer top and bottom borders.

    y1 = int(height * 0.12)

    y2 = int(height * 0.94)

    roi = image[y1:y2, :]

    if roi.size == 0:

        raise ValueError("Segmentation ROI is empty.")

    # Dark pixels represent foreground.

    binary = roi < 128

    # Calculate vertical projection.

    projection = np.sum(binary, axis=0)

    threshold = max(2, int(roi.shape[0] * 0.04))

    active_columns = projection > threshold

    indices = np.where(active_columns)[0]

    if len(indices) == 0:

        raise RuntimeError("No digit regions detected.")

    # Group continuous active columns.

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

    # Filter narrow and low-density regions.

    digit_bounds = []

    for x1, x2 in merged:

        if x2 - x1 < 8:

            continue

        digit = roi[:, x1:x2]

        _, digit_binary = cv2.threshold(

            digit,

            0,

            255,

            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU

        )

        density = np.count_nonzero(digit_binary) / digit_binary.size

        if density < 0.15:

            print(

                f"Rejected region: x={x1}:{x2}, "

                f"density={density:.3f}"

            )

            continue

        digit_bounds.append((x1, x2))

    # Save results.

    output_dir.mkdir(parents=True, exist_ok=True)

    preview = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

    for index, (x1, x2) in enumerate(digit_bounds, start=1):

        digit = roi[:, x1:x2]

        output_path = output_dir / f"digit_{index}.jpg"

        cv2.imwrite(str(output_path), digit)

        cv2.rectangle(

            preview,

            (x1, 0),

            (x2 - 1, roi.shape[0] - 1),

            (0, 255, 0),

            2

        )

        print(

            f"Digit {index}: x={x1}:{x2}, "

            f"width={x2 - x1}"

        )

        print(f"Saved: {output_path}")

    preview_path = output_dir / "segmentation_preview.jpg"

    cv2.imwrite(str(preview_path), preview)

    print(f"\nTotal digit regions: {len(digit_bounds)}")

    print(f"Preview: {preview_path}")


def main() -> None:

    parser = argparse.ArgumentParser(

        description="FieldLens standalone digit segmentation"

    )

    parser.add_argument(

        "image",

        help="Path to preprocessed binary display image"

    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_absolute():

        image_path = ROOT / image_path

    output_dir = DEFAULT_OUTPUT / image_path.parent.name

    print(f"Input: {image_path.resolve()}")

    print(f"Output: {output_dir.resolve()}")

    segment_digits(image_path, output_dir)


if __name__ == "__main__":

    main()
 