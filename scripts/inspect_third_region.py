import cv2
import numpy as np

path = r"results\preprocessed\EN (2)\08_digit_otsu.jpg"
image = cv2.imread(path, 0)

roi = image[:int(image.shape[0] * 0.94), :]
projection = np.sum(roi < 128, axis=0)

print("Third candidate: x=229 to 339")
for start in range(229, 339, 10):
    end = min(start + 10, 339)
    values = projection[start:end]
    print(f"x={start:3d}-{end:3d}: "
          f"min={values.min():3d}, "
          f"max={values.max():3d}, "
          f"mean={values.mean():.1f}")
