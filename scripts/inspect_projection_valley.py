import cv2
import numpy as np

path = r"results\preprocessed\EN (2)\08_digit_otsu.jpg"
image = cv2.imread(path, 0)

roi = image[:int(image.shape[0] * 0.94), :]
projection = np.sum(roi < 128, axis=0)

for x in range(260, 311):
    print(f"x={x}: {projection[x]}")

