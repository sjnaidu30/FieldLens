from pathlib import Path
import csv
from ultralytics import YOLO

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"
IMAGE_DIR = Path("dataset/images/val")
LABEL_DIR = Path("dataset/labels/val")
FAILURE_REPORT = Path(
   "data/processed/lcd_failures/failure_report.csv"
)
OUTPUT_DIR = Path(
   "data/processed/lcd_failures/diagnostic_results"
)
LCD_CLASS_ID = 1
# Deliberately lower than our normal threshold.
DIAGNOSTIC_CONFIDENCE = 0.001

# --------------------------------------------------
# VERIFY FILES
# --------------------------------------------------
for path in [MODEL_PATH, IMAGE_DIR, FAILURE_REPORT]:
   if not path.exists():
       raise FileNotFoundError(f"Missing: {path.resolve()}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD FAILED IMAGE NAMES
# --------------------------------------------------
with open(FAILURE_REPORT, newline="", encoding="utf-8") as file:
   reader = csv.DictReader(file)
   failed_images = [row["image"] for row in reader]
print("Images to investigate:", len(failed_images))

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
model = YOLO(str(MODEL_PATH))
print("Model loaded.")
print("Model classes:", model.names)

# --------------------------------------------------
# INVESTIGATE EACH FAILURE
# --------------------------------------------------
for filename in failed_images:
   print("\n" + "=" * 55)
   print("IMAGE:", filename)
   image_path = IMAGE_DIR / filename
   label_path = LABEL_DIR / f"{Path(filename).stem}.txt"
   # 1. Inspect ground-truth annotations.
   if label_path.exists():
       ground_truth = []
       with open(label_path, "r", encoding="utf-8") as file:
           for line in file:
               parts = line.strip().split()
               if len(parts) >= 5:
                   class_id = int(float(parts[0]))
                   ground_truth.append(class_id)
       lcd_annotations = ground_truth.count(LCD_CLASS_ID)
       print("Ground-truth classes:", ground_truth)
       print("Ground-truth LCD boxes:", lcd_annotations)
   else:
       print("GROUND TRUTH LABEL FILE: NOT FOUND")
   # 2. Run YOLO at a very low confidence threshold.
   results = model.predict(
       source=str(image_path),
       conf=DIAGNOSTIC_CONFIDENCE,
       verbose=False
   )
   result = results[0]
   print("\nPREDICTED BOXES:")
   if len(result.boxes) == 0:
       print("No predictions returned.")
   else:
       for box in result.boxes:
           class_id = int(box.cls[0])
           confidence = float(box.conf[0])
           coordinates = box.xyxy[0].tolist()
           class_name = model.names[class_id]
           print(
               f"Class: {class_id} ({class_name}) | "
               f"Confidence: {confidence:.4f} | "
               f"Coordinates: {coordinates}"
           )
   # 3. Count LCD predictions at different thresholds.
   lcd_confidences = [
       float(box.conf[0])
       for box in result.boxes
       if int(box.cls[0]) == LCD_CLASS_ID
   ]
   print("\nLCD DETECTION ANALYSIS:")
   for threshold in [0.001, 0.01, 0.05, 0.10, 0.25, 0.50]:
       count = sum(
           confidence >= threshold
           for confidence in lcd_confidences
       )
       print(
           f"Threshold {threshold:.3f}: "
           f"{count} LCD detection(s)"
       )
   # 4. Save diagnostic visualisation.
   annotated_image = result.plot()
   output_path = (
       OUTPUT_DIR / f"{Path(filename).stem}_diagnostic.jpg"
   )
   result_saved = __import__("cv2").imwrite(
       str(output_path),
       annotated_image
   )
   if result_saved:
       print("Diagnostic image saved:", output_path)

print("\n" + "=" * 55)
print("FAILURE DIAGNOSIS COMPLETED.")
print("Results folder:", OUTPUT_DIR.resolve())