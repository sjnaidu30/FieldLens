import cv2
import numpy as np
IMAGE_PATH = "results/preprocessed/16593/08_digit_otsu.jpg"
OUTPUT_PATH = "results/components_16593.jpg"
img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
if img is None:
   raise FileNotFoundError(IMAGE_PATH)
binary = (img < 128).astype(np.uint8)
count, labels, stats, centroids = (
   cv2.connectedComponentsWithStats(binary, 8)
)
preview = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
for i in range(1, count):
   x, y, w, h, area = stats[i]
   if area < 3:
       continue
   cv2.rectangle(
       preview,
       (x, y),
       (x + w, y + h),
       (0, 255, 0),
       1
   )
   cv2.putText(
       preview,
       str(i),
       (x, max(y - 4, 10)),
       cv2.FONT_HERSHEY_SIMPLEX,
       0.35,
       (0, 0, 255),
       1
   )
cv2.imwrite(OUTPUT_PATH, preview)
print(f"Saved: {OUTPUT_PATH}")