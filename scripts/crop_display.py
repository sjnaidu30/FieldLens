from pathlib import Path
import cv2
from ultralytics import YOLO
import pytesseract

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"
IMAGE_PATH = Path("dataset/images/val/1000500639.jpg")
OUTPUT_DIR = Path("data/processed/display_crops")
# Explicit path to Tesseract on the Windows VM.
pytesseract.pytesseract.tesseract_cmd = (
   r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
CONFIDENCE_THRESHOLD = 0.25
DISPLAY_CLASS_ID = 1
PAD_X = 10
PAD_Y = 10
SCALE_FACTOR = 3

# --------------------------------------------------
# 2. VERIFY INPUT FILES
# --------------------------------------------------
print("Model exists:", MODEL_PATH.exists())
print("Image exists:", IMAGE_PATH.exists())
if not MODEL_PATH.exists():
   raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not IMAGE_PATH.exists():
   raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# --------------------------------------------------
# 3. LOAD ORIGINAL IMAGE
# --------------------------------------------------
image = cv2.imread(str(IMAGE_PATH))
if image is None:
   raise ValueError(f"OpenCV could not read: {IMAGE_PATH}")
print("Image loaded successfully!")
print("Original dimensions (height, width, channels):", image.shape)

# --------------------------------------------------
# 4. LOAD YOLO MODEL AND DETECT OBJECTS
# --------------------------------------------------
model = YOLO(str(MODEL_PATH))
print("YOLO model loaded successfully!")
results = model.predict(
   source=image,
   conf=CONFIDENCE_THRESHOLD,
   verbose=False
)
result = results[0]
print("\nDetections:")
for box in result.boxes:
   class_id = int(box.cls[0])
   confidence = float(box.conf[0])
   coordinates = box.xyxy[0].tolist()
   print(
       f"Class: {class_id}, "
       f"Confidence: {confidence:.2f}, "
       f"Coordinates: {coordinates}"
   )

# --------------------------------------------------
# 5. SELECT LCD DISPLAY DETECTION
# --------------------------------------------------
display_detections = [
   box
   for box in result.boxes
   if int(box.cls[0]) == DISPLAY_CLASS_ID
]
if not display_detections:
   raise ValueError(
       "No LCD display detected. "
       "Try another image or review the detection threshold."
   )
# If multiple LCD detections exist, select the one
# with the highest confidence.
display_box = max(
   display_detections,
   key=lambda box: float(box.conf[0])
)
display_confidence = float(display_box.conf[0])
print(f"\nSelected LCD confidence: {display_confidence:.2f}")

# --------------------------------------------------
# 6. GET BOUNDING BOX AND ADD PADDING
# --------------------------------------------------
x1, y1, x2, y2 = map(
   int, display_box.xyxy[0].tolist()
)
# Prevent padding from extending outside the image.
x1 = max(0, x1 - PAD_X)
y1 = max(0, y1 - PAD_Y)
x2 = min(image.shape[1], x2 + PAD_X)
y2 = min(image.shape[0], y2 + PAD_Y)

# --------------------------------------------------
# 7. CROP LCD FROM ORIGINAL IMAGE
# --------------------------------------------------
crop = image[y1:y2, x1:x2]
if crop.size == 0:
   raise ValueError("LCD crop is empty.")
print("Display crop dimensions:", crop.shape)

# --------------------------------------------------
# 8. CREATE OUTPUT DIRECTORY
# --------------------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 9. SAVE ORIGINAL COLOUR CROP
# --------------------------------------------------
crop_path = OUTPUT_DIR / "lcd_crop.jpg"
if not cv2.imwrite(str(crop_path), crop):
   raise RuntimeError(f"Failed to save crop: {crop_path}")
print("LCD crop saved to:", crop_path.resolve())

# --------------------------------------------------
# 10. GRAYSCALE PREPROCESSING
# --------------------------------------------------
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

# --------------------------------------------------
# 11. ENLARGE IMAGE
# --------------------------------------------------
resized = cv2.resize(
   gray,
   None,
   fx=SCALE_FACTOR,
   fy=SCALE_FACTOR,
   interpolation=cv2.INTER_CUBIC
)
print("Preprocessed dimensions:", resized.shape)

# --------------------------------------------------
# 12. SAVE PREPROCESSED IMAGE
# --------------------------------------------------
preprocessed_path = OUTPUT_DIR / "lcd_preprocessed.jpg"
if not cv2.imwrite(str(preprocessed_path), resized):
   raise RuntimeError(
       f"Failed to save preprocessed image: {preprocessed_path}"
   )
print("Preprocessed LCD saved to:", preprocessed_path.resolve())
print("\nFieldLens crop and preprocessing completed successfully.")