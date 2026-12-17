
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms as T
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"

OUTPUT_DIR = ROOT / "results" / "detections"
CROP_DIR = ROOT / "results" / "crops"
RECOGNITION_DIR = ROOT / "results" / "recognition"

CLASS_NAMES = {
    0: "multimeter",
    1: "display",
}

DEFAULT_CONFIDENCE = 0.25


# ============================================================
# PARSEQ MODEL LOADING
# ============================================================

def load_parseq():
    """
    Load pretrained PARSeq and prepare its image transformation.

    The model is loaded once per pipeline execution.
    """

    from strhub.models.utils import load_from_checkpoint

    print("[FieldLens] Loading PARSeq...")

    model = load_from_checkpoint(
        "pretrained=parseq"
    )

    model = model.eval().to("cpu")

    transform = T.Compose([
        T.Resize(
            model.hparams.img_size,
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.ToTensor(),
        T.Normalize(0.5, 0.5),
    ])

    print("[FieldLens] PARSeq loaded successfully.")

    return model, transform


# ============================================================
# PARSEQ RECOGNITION
# ============================================================

def recognize_display(model, transform, crop):
    """
    Recognize the complete display crop using PARSeq.

    No seven-segment preprocessing, digit segmentation,
    decimal insertion, or character cleanup is performed.
    """

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB,
    )

    pil_image = Image.fromarray(rgb)

    tensor = transform(pil_image).unsqueeze(0)

    with torch.inference_mode():
        probabilities = model(tensor).softmax(-1)

        predictions, token_probabilities = (
            model.tokenizer.decode(probabilities)
        )

    prediction = str(predictions[0])

    token_confidences = (
        token_probabilities[0]
        .detach()
        .cpu()
        .tolist()
    )

    return prediction, token_confidences


# ============================================================
# OUTPUT HELPERS
# ============================================================

def save_image(path: Path, image):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(path),
        image,
    )

    if not success:
        raise RuntimeError(
            f"Could not save image: {path}"
        )


def save_report(image_stem: str, report: dict):
    RECOGNITION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        RECOGNITION_DIR / f"{image_stem}_report.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(
            report,
            stream,
            indent=4,
            ensure_ascii=False,
        )

    return output_path


# ============================================================
# MAIN PIPELINE
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "FieldLens multimeter detection and "
            "PARSeq display recognition pipeline."
        )
    )

    parser.add_argument(
        "image",
        help="Input photograph",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="YOLO detection confidence threshold",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # 1. VALIDATE INPUTS
    # --------------------------------------------------------

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1.")

    image_path = Path(args.image)

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    image_path = image_path.resolve()

    print("\n========== FIELDLENS ==========")
    print(f"[FieldLens] Input: {image_path}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO checkpoint not found: {MODEL_PATH}"
        )

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not decode input image: {image_path}"
        )

    for folder in (
        OUTPUT_DIR,
        CROP_DIR,
        RECOGNITION_DIR,
    ):
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    # --------------------------------------------------------
    # 2. LOAD YOLO AND DETECT OBJECTS
    # --------------------------------------------------------

    print("\n[FieldLens] Loading YOLO detector...")

    detector = YOLO(str(MODEL_PATH))

    print("[FieldLens] Running object detection...")

    results = detector.predict(
        source=image,
        conf=args.conf,
        verbose=False,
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
                box.xyxy[0].tolist(),
            )

            label = CLASS_NAMES.get(
                class_id,
                f"class_{class_id}",
            )

            detections.append({
                "class": label,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
            })

            print(
                f"[FieldLens] {label}: "
                f"{confidence:.3f} "
                f"| bbox=({x1}, {y1}, {x2}, {y2})"
            )

            if class_id == 1:
                display_candidates.append(
                    (
                        confidence,
                        index,
                        x1,
                        y1,
                        x2,
                        y2,
                    )
                )

    # --------------------------------------------------------
    # 3. SAVE ANNOTATED DETECTION IMAGE
    # --------------------------------------------------------

    annotated_path = (
        OUTPUT_DIR / f"{image_path.stem}_detected.jpg"
    )

    save_image(
        annotated_path,
        annotated,
    )

    # --------------------------------------------------------
    # 4. INITIALIZE RECOGNITION REPORT
    # --------------------------------------------------------

    report = {
        "input_image": image_path.name,
        "detector_model": str(
            MODEL_PATH.relative_to(ROOT)
        ),
        "recognizer": "PARSeq",
        "confidence_threshold": args.conf,
        "detections": detections,
        "display_detected": False,
        "display_confidence": None,
        "display_bbox": None,
        "crop_path": None,
        "crop_width": None,
        "crop_height": None,
        "prediction": None,
        "token_confidences": [],
        "digit_count": 0,
        "recognition_status": None,
        "error": None,
    }

    # --------------------------------------------------------
    # 5. SELECT HIGHEST-CONFIDENCE DISPLAY
    # --------------------------------------------------------

    if not display_candidates:

        print("\n[FieldLens] No display detected.")

        report["recognition_status"] = "NO_DISPLAY"

        report_path = save_report(
            image_path.stem,
            report,
        )

        print_final_report(
            report,
            annotated_path,
            report_path,
        )

        return 0

    (
        confidence,
        detection_index,
        x1,
        y1,
        x2,
        y2,
    ) = max(
        display_candidates,
        key=lambda item: item[0],
    )

    height, width = image.shape[:2]

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    report["display_detected"] = True
    report["display_confidence"] = confidence
    report["display_bbox"] = [x1, y1, x2, y2]

    if x2 <= x1 or y2 <= y1:

        print("[FieldLens] Invalid display bounding box.")

        report["recognition_status"] = "INVALID_CROP"

        report_path = save_report(
            image_path.stem,
            report,
        )

        print_final_report(
            report,
            annotated_path,
            report_path,
        )

        return 0

    # --------------------------------------------------------
    # 6. EXTRACT ORIGINAL DISPLAY CROP
    # --------------------------------------------------------

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:

        report["recognition_status"] = "INVALID_CROP"

        report_path = save_report(
            image_path.stem,
            report,
        )

        print_final_report(
            report,
            annotated_path,
            report_path,
        )

        return 0

    crop_path = (
        CROP_DIR / f"{image_path.stem}_display_{detection_index}.png"
    )

    save_image(
        crop_path,
        crop,
    )

    report["crop_path"] = str(
        crop_path.relative_to(ROOT)
    )

    report["crop_width"] = int(crop.shape[1])
    report["crop_height"] = int(crop.shape[0])

    print(
        f"\n[FieldLens] Display crop saved: {crop_path}"
    )

    # --------------------------------------------------------
    # 7. LOAD PARSEQ AND RECOGNIZE DISPLAY
    # --------------------------------------------------------

    try:

        parseq, transform = load_parseq()

        print("[FieldLens] Recognizing display...")

        prediction, token_confidences = recognize_display(
            parseq,
            transform,
            crop,
        )

        report["prediction"] = prediction
        report["token_confidences"] = token_confidences

        report["digit_count"] = sum(
            character.isdigit()
            for character in prediction
        )

        if prediction == "":
            report["recognition_status"] = "OCR_EMPTY"
        else:
            report["recognition_status"] = "OCR_RESULT"

    except Exception as error:

        report["recognition_status"] = "MODEL_OR_RECOGNITION_FAILURE"
        report["error"] = (
            f"{type(error).__name__}: {error}"
        )

        print(
            f"\n[FieldLens] Recognition failed: {error}"
        )

    # --------------------------------------------------------
    # 8. SAVE REPORT
    # --------------------------------------------------------

    report_path = save_report(
        image_path.stem,
        report,
    )

    print_final_report(
        report,
        annotated_path,
        report_path,
    )

    if report["recognition_status"] in {
        "MODEL_OR_RECOGNITION_FAILURE",
        "OCR_EMPTY",
    }:
        return 1

    return 0


# ============================================================
# FINAL REPORT
# ============================================================

def print_final_report(
    report: dict,
    annotated_path: Path,
    report_path: Path,
):

    print("\n========== FIELDLENS REPORT ==========")

    print(
        f"Input image: {report['input_image']}"
    )

    print(
        f"Total detections: {len(report['detections'])}"
    )

    print(
        f"Display detected: "
        f"{'Yes' if report['display_detected'] else 'No'}"
    )

    if report["display_detected"]:
        print(
            f"Display confidence: "
            f"{report['display_confidence']:.3f}"
        )

    if report["prediction"] is not None:

        print(
            f"Recognized reading: {report['prediction']!r}"
        )

        print(
            f"Digit count: {report['digit_count']}"
        )

    else:
        print("Recognized reading: Unavailable")

    print(
        f"Recognition status: {report['recognition_status']}"
    )

    if report["error"]:
        print(f"Error: {report['error']}")

    print(f"Annotated image: {annotated_path}")
    print(f"Recognition report: {report_path}")

    print("======================================\n")


if __name__ == "__main__":
    sys.exit(main())
