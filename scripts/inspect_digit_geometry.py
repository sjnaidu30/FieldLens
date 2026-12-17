from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]
INPUT = (
   ROOT
   / "results"
   / "segmented_digits"
   / "1000500639"
   / "digit_2.jpg"
)
OUTPUT = ROOT / "results" / "1000500639"/ "digit_2_geometry.jpg"
SEGMENTS = {
   "a": (0.15, 0.00, 0.85, 0.16),
   "b": (0.65, 0.10, 0.83, 0.38),
   "c": (0.65, 0.52, 0.83, 0.80),
   "d": (0.25, 0.78, 0.75, 0.95),
   "e": (0.05, 0.55, 0.22, 0.82),
   "f": (0.05, 0.18, 0.22, 0.45),
   "g": (0.30, 0.38, 0.70, 0.54),
}
image = cv2.imread(str(INPUT), cv2.IMREAD_GRAYSCALE)
if image is None:
   raise FileNotFoundError(INPUT)
height, width = image.shape
preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
for name, (x1, y1, x2, y2) in SEGMENTS.items():
   left = int(x1 * width)
   top = int(y1 * height)
   right = int(x2 * width)
   bottom = int(y2 * height)
   cv2.rectangle(
       preview,
       (left, top),
       (right, bottom),
       (0, 255, 0),
       2
   )
   cv2.putText(
       preview,
       name,
       (left, max(12, top - 4)),
       cv2.FONT_HERSHEY_SIMPLEX,
       0.4,
       (0, 0, 255),
       1
   )
   OUTPUT.parent.mkdir(parents=True, exist_ok=True)
if not cv2.imwrite(str(OUTPUT), preview):
   raise RuntimeError(f"Failed to save image: {OUTPUT}")
cv2.imwrite(str(OUTPUT), preview)
print(f"Image dimensions: {width} x {height}")
print(f"Saved diagnostic image: {OUTPUT}")
