from pathlib import Path
import csv
import cv2
from ultralytics import YOLO


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"
IMAGE_DIR = Path("dataset/images/val")
OUTPUT_DIR = Path("data/processed/lcd_failures")
DISPLAY_CLASS_ID = 1
CONFIDENCE_THRESHOLD = 0.25
PAD_X = 10
PAD_Y = 10

# --------------------------------------------------
# 2. VERIFY INPUTS
# --------------------------------------------------
if not MODEL_PATH.exists():
   raise FileNotFoundError(f"Model not found: {MODEL_PATH.resolve()}")
if not IMAGE_DIR.exists():
   raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR.resolve()}")
image_paths = sorted(
   p for p in IMAGE_DIR.iterdir()
   if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
if not image_paths:
   raise ValueError("No validation images found.")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("Validation images:", len(image_paths))

# --------------------------------------------------
# 3. LOAD YOLO
# --------------------------------------------------
model = YOLO(str(MODEL_PATH))
print("Model loaded successfully.")

# --------------------------------------------------
# 4. ANALYSE EVERY IMAGE
# --------------------------------------------------
failure_records = []
for image_path in image_paths:
   image = cv2.imread(str(image_path))
   if image is None:
       failure_records.append({
           "image": image_path.name,
           "reason": "Image could not be read",
           "lcd_confidence": ""
       })
       continue
   results = model.predict(
       source=image,
       conf=CONFIDENCE_THRESHOLD,
       verbose=False
   )
   result = results[0]
   display_boxes = [
       box for box in result.boxes
       if int(box.cls[0]) == DISPLAY_CLASS_ID
   ]
   if not display_boxes:
       reason = "No LCD detection"
       annotated = result.plot()
       output_path = OUTPUT_DIR / f"{image_path.stem}_failed.jpg"
       cv2.imwrite(str(output_path), annotated)
       failure_records.append({
           "image": image_path.name,
           "reason": reason,
           "lcd_confidence": ""
       })
       print(f"FAILED: {image_path.name} | {reason}")
       continue
   # Select highest-confidence LCD detection.
   display_box = max(
       display_boxes,
       key=lambda box: float(box.conf[0])
   )
   confidence = float(display_box.conf[0])
   x1, y1, x2, y2 = map(
       int, display_box.xyxy[0].tolist()
   )
   # Add padding and keep coordinates inside image.
   x1 = max(0, x1 - PAD_X)
   y1 = max(0, y1 - PAD_Y)
   x2 = min(image.shape[1], x2 + PAD_X)
   y2 = min(image.shape[0], y2 + PAD_Y)
   crop = image[y1:y2, x1:x2]
   if crop.size == 0:
       reason = "Empty LCD crop"
       output_path = OUTPUT_DIR / f"{image_path.stem}_failed.jpg"
       cv2.imwrite(str(output_path), result.plot())
       failure_records.append({
           "image": image_path.name,
           "reason": reason,
           "lcd_confidence": round(confidence, 3)
       })
       print(f"FAILED: {image_path.name} | {reason}")
       continue
   print(
       f"SUCCESS: {image_path.name} | "
       f"LCD confidence: {confidence:.2f}"
   )

# --------------------------------------------------
# 5. SAVE FAILURE REPORT
# --------------------------------------------------
report_path = OUTPUT_DIR / "failure_report.csv"
with open(report_path, "w", newline="", encoding="utf-8") as file:
   writer = csv.DictWriter(
       file,
       fieldnames=["image", "reason", "lcd_confidence"]
   )
   writer.writeheader()
   writer.writerows(failure_records)

# --------------------------------------------------
# 6. SUMMARY
# --------------------------------------------------
print("\n========== FAILURE ANALYSIS ==========")
print("Total images:", len(image_paths))
print("Failed images:", len(failure_records))
print("Successful images:", len(image_paths) - len(failure_records))
print("\nFailure categories:")
for record in failure_records:
   print(
       record["image"],
       "->",
       record["reason"]
   )
print("\nFailure images saved in:", OUTPUT_DIR.resolve())
print("Failure report saved in:", report_path.resolve())
print("======================================")