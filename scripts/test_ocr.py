import sys

from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from run_fieldlens import (

    MODEL_PATH,

    CLASS_NAMES,

    preprocess_display,

    segment_digits,

    decode_digit,

    detect_decimal_point,

    insert_decimal_point,

)

from ultralytics import YOLO


IMAGE_DIR = ROOT / "dataset" / "images" / "val"

OUTPUT_CSV = ROOT / "results" / "ocr_validation_predictions.csv"

model = YOLO(str(MODEL_PATH))

rows = []

image_paths = sorted(

    path for path in IMAGE_DIR.iterdir()

    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}

)

for image_path in image_paths:

    print(f"\nProcessing: {image_path.name}")

    image = cv2.imread(str(image_path))

    if image is None:

        print("ERROR: Could not load image")

        continue

    results = model.predict(

        source=image,

        conf=0.25,

        verbose=False,

    )

    result = results[0]

    displays = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            if CLASS_NAMES.get(class_id) != "display":

                continue

            confidence = float(box.conf.item())

            x1, y1, x2, y2 = map(

                int, box.xyxy[0].tolist()

            )

            displays.append(

                (confidence, x1, y1, x2, y2)

            )

    if not displays:

        rows.append({

            "image": image_path.name,

            "status": "NO_DISPLAY",

            "prediction": "",

            "digit_count": 0,

        })

        continue

    _, x1, y1, x2, y2 = max(

        displays, key=lambda item: item[0]

    )

    height, width = image.shape[:2]

    crop = image[

        max(0, y1):min(height, y2),

        max(0, x1):min(width, x2),

    ]

    digit_roi, digit_otsu = preprocess_display(crop)

    decimal_candidates = detect_decimal_point(digit_otsu)

    digits, roi, bounds, y_offset = segment_digits(

        digit_otsu

    )

    decoded = [

        decode_digit(digit_image)[0]

        for digit_image in digits

    ]

    reading = "".join(decoded)

    if digits and "?" not in reading:

        reading = insert_decimal_point(

            reading,

            bounds,

            decimal_candidates,

            roi.shape[0],

            y_offset,

        )

    status = (

        "OCR_RESULT"

        if digits and "?" not in reading

        else "OCR_FAILED"

    )

    rows.append({

        "image": image_path.name,

        "status": status,

        "prediction": reading,

        "digit_count": len(digits),

    })

    print(f"Prediction: {reading}")

import csv

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_CSV.open(

    "w", newline="", encoding="utf-8"

) as file:

    writer = csv.DictWriter(

        file,

        fieldnames=[

            "image",

            "status",

            "prediction",

            "digit_count",

        ],

    )

    writer.writeheader()

    writer.writerows(rows)

print("\n========== VALIDATION SUMMARY ==========")

print("Images:", len(image_paths))

print("Processed:", len(rows))

print("Display detected:", sum(

    row["status"] != "NO_DISPLAY" for row in rows

))

print("OCR failed:", sum(

    row["status"] == "OCR_FAILED" for row in rows

))

print("Predictions saved:", OUTPUT_CSV)
 