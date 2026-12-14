from pathlib import Path
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

# ==================================================
# CONFIGURATION
# ==================================================
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"
OUTPUT_DIR = ROOT / "results" / "detections"
CROP_DIR = ROOT / "results" / "crops"
PROCESSED_DIR = ROOT / "results" / "preprocessed"
SEGMENTED_DIR = ROOT / "results" / "segmented_digits"
CLASS_NAMES = {
   0: "multimeter",
   1: "display",
}
SEGMENTS = {
   "a": (0.15, 0.00, 0.85, 0.16),
   "b": (0.65, 0.10, 0.83, 0.38),
   "c": (0.65, 0.52, 0.83, 0.80),
   "d": (0.25, 0.78, 0.75, 0.95),
   "e": (0.05, 0.55, 0.22, 0.82),
   "f": (0.05, 0.18, 0.22, 0.45),
   "g": (0.20, 0.38, 0.80, 0.54),
}

# ==================================================
# STAGE 1: DISPLAY PREPROCESSING
# ==================================================
def preprocess_display(crop):
   enlarged = cv2.resize(
       crop,
       None,
       fx=3,
       fy=3,
       interpolation=cv2.INTER_CUBIC
   )
   gray = cv2.cvtColor(
       enlarged,
       cv2.COLOR_BGR2GRAY
   )
   clahe = cv2.createCLAHE(
       clipLimit=2.0,
       tileGridSize=(8, 8)
   )
   enhanced = clahe.apply(gray)
   denoised = cv2.bilateralFilter(
       enhanced,
       d=7,
       sigmaColor=50,
       sigmaSpace=50
   )
   height, width = denoised.shape
   x1 = int(width * 0.23)
   x2 = int(width * 0.98)
   y1 = int(height * 0.10)
   y2 = int(height * 0.99)
   digit_roi = denoised[y1:y2, x1:x2]
   _, digit_otsu = cv2.threshold(
       digit_roi,
       0,
       255,
       cv2.THRESH_BINARY + cv2.THRESH_OTSU
   )
   return digit_roi, digit_otsu

# ==================================================
# STAGE 2: DIGIT SEGMENTATION
# ==================================================
def segment_digits(binary_image):
   height, width = binary_image.shape
   y1 = 0;
   y2 = int(height * 0.94)
   roi = binary_image[y1:y2, :]
   binary = roi < 128
   projection = np.sum(binary, axis=0)
   threshold = 20
   active_columns = projection > threshold
   indices = np.where(active_columns)[0]
   if len(indices) == 0:
       return [], roi, [], y1
   # Find continuous groups.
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
           merged[-1] = (
               merged[-1][0],
               x2
           )
       else:
           merged.append((x1, x2))
   # Filter narrow regions and noise.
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
           np.count_nonzero(digit_binary)
           / digit_binary.size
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

# ==================================================
# STAGE 3: SEVEN-SEGMENT DECODING
# ==================================================
DIGIT_MAP = {
   frozenset("abcdef"): "0",
   frozenset("bc"): "1",
   frozenset("abdeg"): "2",
   frozenset("abcdg"): "3",
   frozenset("bcfg"): "4",
   frozenset("acdfg"): "5",
   frozenset("acdefg"): "6",
   frozenset("abc"): "7",
   frozenset("abcdefg"): "8",
   frozenset("abcdfg"): "9",
}

def decode_digit(image, threshold=0.25):
   if (
       image is None
       or not hasattr(image, "shape")
       or len(image.shape) != 2
       or 0 in image.shape
   ):
       raise ValueError("Digit image must be a non-empty 2D array")
   height, width = image.shape
   _, binary = cv2.threshold(
       image,
       0,
       255,
       cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
   )
   height, width = binary.shape
   active_segments = []
   scores = {}
   for name, (x1, y1, x2, y2) in SEGMENTS.items():
       left = int(x1 * width)
       top = int(y1 * height)
       right = int(x2 * width)
       bottom = int(y2 * height)
       region = binary[top:bottom, left:right]
       if region.size == 0:
           raise ValueError(
               f"Empty segment region: {name}"
           )
       occupancy = (
           np.count_nonzero(region)
           / region.size
       )
       scores[name] = occupancy
       segment_threshold = 0.40 if name == "g" else threshold
       if occupancy >= segment_threshold:
           active_segments.append(name)

   # Print diagnostics once, after all segments are measured.
   pattern = frozenset(active_segments)
   digit = DIGIT_MAP.get(pattern)
   if digit is None:
       # A narrow, vertical-only candidate is a 1 only when its right
       # and lower-right evidence is strong and the remaining regions
       # are weak. This is evidence-based, not an aspect-ratio-only rule.
       aspect_ratio = width / height
       vertical_right = (
           scores["b"] >= 0.35
           and scores["c"] >= 0.35
       )
       weak_horizontal = (
           scores["a"] < 0.25
           and scores["f"] < 0.25
       )
       if aspect_ratio < 0.35 and vertical_right and weak_horizontal:
           digit = "1"

   if digit is None:
       # A wide crop with strong top/bottom and weak side evidence can
       # still represent a 0 when fixed zones are distorted. Require
       # all of these observations together instead of using width alone.
       aspect_ratio = width / height
       strong_top_bottom = (
           scores["a"] >= 0.25
           and scores["d"] >= 0.25
       )
       weak_sides = (
           scores["c"] < 0.25
           and scores["e"] < 0.25
           and scores["f"] < 0.25
       )
       if (
           aspect_ratio >= 0.50
           and strong_top_bottom
           and weak_sides
       ):
           digit = "0"

   if digit is None:
       digit = "?"
   print("Segment occupancy:")
   for name, score in scores.items():
       status = (
           "ON"
           if name in active_segments
           else "OFF"
       )
       print(
           f"  {name}: {score:.3f} | {status}"
       )
   print("Active segments:", active_segments)
   print("Segment pattern:", "".join(sorted(pattern)))
   print("Decoded digit:", digit)
   return digit, scores

# ==================================================
# STAGE 4: DECIMAL POINT DETECTION
# ==================================================
def detect_decimal_point(binary_image):
   binary = (
       binary_image < 128
   ).astype(np.uint8)
   count, labels, stats, centroids = (
       cv2.connectedComponentsWithStats(
           binary,
           connectivity=8
       )
   )
   candidates = []
   for i in range(1, count):
       x, y, w, h, area = stats[i]
       if (
           10 <= area <= 500
           and 5 <= w <= 30
           and 5 <= h <= 30
       ):
           candidates.append({
               "component": int(i),
               "x": int(x),
               "y": int(y),
               "width": int(w),
               "height": int(h),
               "area": int(area),
               "center_x": float(centroids[i][0]),
               "center_y": float(centroids[i][1])
           })
   return candidates

# ==================================================
# STAGE 5: DECIMAL POINT ASSOCIATION
# ==================================================
def insert_decimal_point(
   reading,
   digit_bounds,
   decimal_candidates,
   roi_height,
   roi_y_offset
):
   for index, (x1, x2) in enumerate(digit_bounds):
       digit_width = x2 - x1
       lower_right_x = x1 + (0.70 * digit_width)
       lower_right_y = (
           roi_y_offset + (0.60 * roi_height)
       )
       for candidate in decimal_candidates:
           cx = candidate["center_x"]
           cy = candidate["center_y"]
           if (
               lower_right_x <= cx <= x2
               and cy >= lower_right_y
           ):
               print(
                   f"[FieldLens] Decimal associated "
                   f"with digit {index + 1} "
                   f"(component {candidate['component']})."
               )
               return (
                   reading[:index + 1]
                   + "."
                   + reading[index + 1:]
               )
   print(
       "[FieldLens] No valid decimal association."
   )
   return reading

# ==================================================
# STAGE 6: SAVE PIPELINE OUTPUTS
# ==================================================
def save_pipeline_outputs(
   image_stem,
   digit_roi,
   digit_otsu,
   digits,
   roi
):
   processed_folder = PROCESSED_DIR / image_stem
   segmented_folder = SEGMENTED_DIR / image_stem
   processed_folder.mkdir(
       parents=True,
       exist_ok=True
   )
   segmented_folder.mkdir(
       parents=True,
       exist_ok=True
   )
   cv2.imwrite(
       str(processed_folder / "07_digit_roi.jpg"),
       digit_roi
   )
   cv2.imwrite(
       str(processed_folder / "08_digit_otsu.jpg"),
       digit_otsu
   )
   for index, digit_image in enumerate(
       digits,
       start=1
   ):
       output_path = (
           segmented_folder / f"digit_{index}.jpg"
       )
       cv2.imwrite(
           str(output_path),
           digit_image
       )
   return segmented_folder

# ==================================================
# STAGE 7: MAIN PIPELINE
# ==================================================
def main():
   parser = argparse.ArgumentParser(
       description="Complete FieldLens recognition pipeline"
   )
   parser.add_argument(
       "image",
       help="Input photograph"
   )
   parser.add_argument(
       "--conf",
       type=float,
       default=0.25
   )
   args = parser.parse_args()
   image_path = Path(args.image)
   if not image_path.is_absolute():
       image_path = ROOT / image_path
       print(f"[FieldLens] Processing image: {image_path.resolve()}")
   if not MODEL_PATH.exists():
       raise FileNotFoundError(
           f"Model checkpoint not found: {MODEL_PATH}"
       )
   if not image_path.exists():
       raise FileNotFoundError(
           f"Input image not found: {image_path}"
       )
   for folder in (
       OUTPUT_DIR,
       CROP_DIR,
       PROCESSED_DIR,
       SEGMENTED_DIR
   ):
       folder.mkdir(
           parents=True,
           exist_ok=True
       )
   image = cv2.imread(str(image_path))
   if image is None:
       raise ValueError(
           "Could not decode input image"
       )
   # 1. YOLO DETECTION
   print("\n[FieldLens] Loading trained model...")
   model = YOLO(str(MODEL_PATH))
   print("[FieldLens] Running detection...")
   results = model.predict(
       source=image,
       conf=args.conf,
       verbose=False
   )
   result = results[0]
   annotated = result.plot()
   detections = []
   display_candidates = []
   if result.boxes is not None:
       for index, box in enumerate(result.boxes):
           class_id = int(box.cls.item())
           confidence = float(box.conf.item())
           x1, y1, x2, y2 = map(
               int,
               box.xyxy[0].tolist()
           )
           label = CLASS_NAMES.get(
               class_id,
               f"class_{class_id}"
           )
           detections.append({
               "class": label,
               "confidence": confidence,
               "bbox": [x1, y1, x2, y2]
           })
           print(
               f"{label}: {confidence:.3f} "
               f"| bbox=({x1}, {y1}, {x2}, {y2})"
           )
           if label == "display":
               display_candidates.append(
                   (confidence, index, x1, y1, x2, y2)
               )
   annotated_path = (
       OUTPUT_DIR / f"{image_path.stem}_detected.jpg"
   )
   cv2.imwrite(
       str(annotated_path),
       annotated
   )
   # 2. SELECT DISPLAY AND CROP
   reading = None
   recognition_status = "FAILED"
   decimal_candidates = []
   if display_candidates:
       confidence, index, x1, y1, x2, y2 = max(
           display_candidates,
           key=lambda item: item[0]
       )
       height, width = image.shape[:2]
       x1 = max(0, x1)
       y1 = max(0, y1)
       x2 = min(width, x2)
       y2 = min(height, y2)
       if x2 > x1 and y2 > y1:
           crop = image[y1:y2, x1:x2]
           crop_path = (
               CROP_DIR /
               f"{image_path.stem}_display_{index}.jpg"
           )
           cv2.imwrite(
               str(crop_path),
               crop
           )
           print(
               "\n[FieldLens] Display crop saved."
           )
           # 3. PREPROCESSING
           print(
               "[FieldLens] Preprocessing display..."
           )
           digit_roi, digit_otsu = preprocess_display(
               crop
           )
           # 4. DECIMAL DETECTION
           print(
               "[FieldLens] Detecting decimal points..."
           )
           decimal_candidates = detect_decimal_point(
               digit_otsu
           )
           for candidate in decimal_candidates:
               print(
                   f"Decimal candidate "
                   f"(component {candidate['component']}): "
                   f"x={candidate['x']}, "
                   f"y={candidate['y']}, "
                   f"w={candidate['width']}, "
                   f"h={candidate['height']}, "
                   f"area={candidate['area']}"
               )
           print(
               f"[FieldLens] Decimal candidates: "
               f"{len(decimal_candidates)}"
           )
           # 5. DIGIT SEGMENTATION
           print(
               "[FieldLens] Segmenting digits..."
           )
           (
               digits,
               roi,
               digit_bounds,
               roi_y_offset
           ) = segment_digits(digit_otsu)
           print(
               f"[FieldLens] Detected "
               f"{len(digits)} digit regions."
           )
           save_pipeline_outputs(
               image_path.stem,
               digit_roi,
               digit_otsu,
               digits,
               roi
           )
           # 6. DIGIT DECODING
           print(
               "[FieldLens] Decoding digits..."
           )
           if digits:
               decoded = []
               for digit_index, digit_image in enumerate(
                   digits,
                   start=1
               ):
                   print(
                       f"\n[FieldLens] Digit {digit_index}"
                   )
                   digit, scores = decode_digit(
                       digit_image
                   )
                   if digit == "?":
                       digit_height, digit_width = digit_image.shape
                       aspect_ratio = digit_width / digit_height
                       if aspect_ratio < 0.35:
                           print(
                               "[FieldLens] Rejected unknown "
                               "narrow segment fragment."
                           )
                           continue
                   decoded.append(digit)
               reading = "".join(decoded)
               if "?" not in reading:
                   reading = insert_decimal_point(
                       reading,
                       digit_bounds,
                       decimal_candidates,
                       roi.shape[0],
                       roi_y_offset
                   )
                   recognition_status = "SUCCESS"
               else:
                   recognition_status = "PARTIAL"
   else:
       print(
           "\n[FieldLens] No display detected."
       )
   # 7. FINAL REPORT
   print(
       "\n========== FIELDLENS REPORT =========="
   )
   print(
       f"Input image: {image_path.name}"
   )
   print(
       f"Total detections: {len(detections)}"
   )
   print(
       f"Display detected: "
       f"{'Yes' if display_candidates else 'No'}"
   )
   if reading is not None:
       print(
           f"Recognized reading: {reading}"
       )
       print(
           f"Digit count: "
           f"{sum(char.isdigit() for char in reading)}"
       )
   else:
       print(
           "Recognized reading: Unavailable"
       )
   print(
       f"Decimal candidates: {len(decimal_candidates)}"
   )
   print(
       f"Recognition status: {recognition_status}"
   )
   print(
       f"Annotated image: {annotated_path}"
   )
   print(
       "======================================"
   )
   if recognition_status != "SUCCESS":
       print(
           "[FieldLens] Review intermediate images "
           "before trusting the result."
       )

if __name__ == "__main__":
   main()