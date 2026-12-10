from pathlib import Path

import cv2

from ultralytics import YOLO


# --------------------------------------------------

# 1. CONFIGURATION

# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"
IMAGE_DIR = Path("dataset/images/val")

OUTPUT_DIR = Path("data/processed/lcd_variation")

CROP_DIR = OUTPUT_DIR / "crops"

DISPLAY_CLASS_ID = 1

CONFIDENCE_THRESHOLD = 0.25

THUMB_WIDTH = 300

THUMB_HEIGHT = 180

LABEL_HEIGHT = 35

COLUMNS = 3


# --------------------------------------------------

# 2. VERIFY INPUTS

# --------------------------------------------------

if not MODEL_PATH.exists():

    raise FileNotFoundError(f"Model not found: {MODEL_PATH.resolve()}")

if not IMAGE_DIR.exists():

    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR.resolve()}")

image_paths = sorted(

    path for path in IMAGE_DIR.iterdir()

    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}

)

if not image_paths:

    raise ValueError(f"No images found in {IMAGE_DIR.resolve()}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CROP_DIR.mkdir(parents=True, exist_ok=True)

print("Images found:", len(image_paths))


# --------------------------------------------------

# 3. LOAD MODEL

# --------------------------------------------------

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully.")


# --------------------------------------------------

# 4. DETECT AND SAVE LCD CROPS

# --------------------------------------------------

thumbnails = []

successful_crops = 0

failed_detections = []

for image_path in image_paths:

    image = cv2.imread(str(image_path))

    if image is None:

        print("Could not read:", image_path.name)

        failed_detections.append(image_path.name)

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

        print("No LCD detected:", image_path.name)

        failed_detections.append(image_path.name)

        continue

    # Select the highest-confidence LCD detection.

    display_box = max(

        display_boxes,

        key=lambda box: float(box.conf[0])

    )

    confidence = float(display_box.conf[0])

    x1, y1, x2, y2 = map(

        int, display_box.xyxy[0].tolist()

    )

    # Add a small padding around the LCD.

    pad_x = 10

    pad_y = 10

    x1 = max(0, x1 - pad_x)

    y1 = max(0, y1 - pad_y)

    x2 = min(image.shape[1], x2 + pad_x)

    y2 = min(image.shape[0], y2 + pad_y)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:

        print("Empty crop:", image_path.name)

        failed_detections.append(image_path.name)

        continue

    crop_path = CROP_DIR / f"{image_path.stem}_lcd.jpg"

    if not cv2.imwrite(str(crop_path), crop):

        print("Could not save crop:", image_path.name)

        failed_detections.append(image_path.name)

        continue

    successful_crops += 1

    # Create a thumbnail while preserving aspect ratio.

    height, width = crop.shape[:2]

    scale = min(

        THUMB_WIDTH / width,

        THUMB_HEIGHT / height

    )

    new_width = max(1, int(width * scale))

    new_height = max(1, int(height * scale))

    thumbnail = cv2.resize(

        crop,

        (new_width, new_height),

        interpolation=cv2.INTER_AREA

    )

    # Place thumbnail in a fixed-size black canvas.

    canvas = cv2.copyMakeBorder(

        thumbnail,

        (THUMB_HEIGHT - new_height) // 2,

        THUMB_HEIGHT - new_height - (THUMB_HEIGHT - new_height) // 2,

        (THUMB_WIDTH - new_width) // 2,

        THUMB_WIDTH - new_width - (THUMB_WIDTH - new_width) // 2,

        cv2.BORDER_CONSTANT,

        value=(0, 0, 0)

    )

    thumbnails.append((image_path.name, confidence, canvas))

    print(

        f"Saved {crop_path.name} | "

        f"Confidence: {confidence:.2f} | "

        f"Crop size: {width} x {height}"

    )


# --------------------------------------------------

# 5. CREATE CONTACT SHEET

# --------------------------------------------------

if thumbnails:

    rows = (len(thumbnails) + COLUMNS - 1) // COLUMNS

    sheet = cv2.cvtColor(

        cv2.UMat(

            rows * (THUMB_HEIGHT + LABEL_HEIGHT),

            COLUMNS * THUMB_WIDTH,

            cv2.CV_8UC3

        ).get(),

        cv2.COLOR_BGR2RGB

    )

    # Start with a black background.

    sheet[:] = 0

    for index, (filename, confidence, thumbnail) in enumerate(thumbnails):

        row = index // COLUMNS

        column = index % COLUMNS

        x = column * THUMB_WIDTH

        y = row * (THUMB_HEIGHT + LABEL_HEIGHT)

        sheet[y:y + THUMB_HEIGHT, x:x + THUMB_WIDTH] = thumbnail

        label = f"{filename[:25]}  conf={confidence:.2f}"

        cv2.putText(

            sheet,

            label,

            (x + 5, y + THUMB_HEIGHT + 23),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.45,

            (255, 255, 255),

            1,

            cv2.LINE_AA

        )

    contact_path = OUTPUT_DIR / "lcd_contact_sheet.jpg"

    if not cv2.imwrite(str(contact_path), sheet):

        raise RuntimeError("Could not save contact sheet.")

    print("\nContact sheet saved:", contact_path.resolve())


# --------------------------------------------------

# 6. SUMMARY

# --------------------------------------------------

print("\n========== SUMMARY ==========")

print("Total images:", len(image_paths))

print("Successful LCD crops:", successful_crops)

print("Failed detections or crops:", len(failed_detections))

print("Crop directory:", CROP_DIR.resolve())

print("=============================")
 