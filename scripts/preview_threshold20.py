import cv2
import numpy as np
from pathlib import Path

path = Path(r"results\preprocessed\1000500639\08_digit_otsu.jpg")
image = cv2.imread(str(path), 0)

if image is None:
    raise FileNotFoundError(path)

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

output = Path(r"results\diagnostics\threshold20_1000500639")
output.mkdir(parents=True, exist_ok=True)

number = 0
for x1, x2 in groups:
    if x2 - x1 < 20:
        print(f"Skipped noise: {x1}:{x2}")
        continue

    number += 1
    filename = output / f"candidate_{number}.jpg"
    cv2.imwrite(str(filename), roi[:, x1:x2])
    print(f"Candidate {number}: {x1}:{x2}, width={x2-x1}, saved={filename}")
