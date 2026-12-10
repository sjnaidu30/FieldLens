import cv2
import numpy as np

images = [
    r"results\preprocessed\EN (2)\08_digit_otsu.jpg",
    r"results\preprocessed\01_07_2026_01_50_54_PM\08_digit_otsu.jpg",
    r"results\preprocessed\1000500639\08_digit_otsu.jpg",
]

for path in images:
    image = cv2.imread(path, 0)

    if image is None:
        print(f"\nFAILED TO LOAD: {path}")
        continue

    roi = image[:int(image.shape[0] * 0.94), :]
    projection = np.sum(roi < 128, axis=0)

    threshold = 20
    indices = np.where(projection > threshold)[0]

    groups = []

    if len(indices):
        start = previous = indices[0]

        for x in indices[1:]:
            if x - previous > 3:
                groups.append((start, previous + 1))
                start = x

            previous = x

        groups.append((start, previous + 1))

    print("\n" + "=" * 60)
    print("IMAGE:", path)
    print("SHAPE:", image.shape)
    print("CANDIDATES:", len(groups))

    accepted = 0

    for i, (x1, x2) in enumerate(groups, 1):
        width = x2 - x1

        if width < 8:
            print(f"Candidate {i}: REJECTED | width={width} < 8")
            continue

        digit_crop = roi[:, x1:x2]

        _, digit_binary = cv2.threshold(
            digit_crop,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        density = np.count_nonzero(digit_binary) / digit_binary.size

        if density < 0.15:
            print(
                f"Candidate {i}: REJECTED | "
                f"width={width}, density={density:.3f} < 0.15"
            )
            continue

        accepted += 1
        print(
            f"Candidate {i}: ACCEPTED | "
            f"width={width}, density={density:.3f}"
        )

    print("TOTAL ACCEPTED:", accepted)
