"""Experimental FieldLens recognition orchestration without production writes."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .decimal_detection import DecimalDetection, detect_decimal_point
from .preprocessing import PreparedDisplay, prepare_display
from .recognition import DigitRecognition, classify_candidate
from .segmentation import DigitCandidate, SegmentationResult, segment_candidates


@dataclass
class CandidateResult:
    candidate: DigitCandidate
    recognition: DigitRecognition


@dataclass
class ImageRecognition:
    image_name: str
    status: str
    detection_confidence: float | None
    display_bbox: tuple[int, int, int, int] | None
    preprocessing: PreparedDisplay | None
    segmentation: SegmentationResult | None
    candidates: list[CandidateResult]
    decimal: DecimalDetection | None
    partial_reading: str
    final_reading: str | None
    failure_reason: str


def _empty_result(name: str, reason: str) -> ImageRecognition:
    return ImageRecognition(
        image_name=name,
        status="NO_DISPLAY",
        detection_confidence=None,
        display_bbox=None,
        preprocessing=None,
        segmentation=None,
        candidates=[],
        decimal=None,
        partial_reading="",
        final_reading=None,
        failure_reason=reason,
    )


def recognize_display_crop(crop: np.ndarray, image_name: str = "") -> ImageRecognition:
    """Run adaptive preprocessing, segmentation, digit classification, and decimal insertion."""
    prepared = prepare_display(crop)
    segmentation = segment_candidates(prepared.foreground)
    classified = [
        CandidateResult(candidate, classify_candidate(candidate.foreground))
        for candidate in segmentation.candidates
    ]
    decimal = detect_decimal_point(
        prepared.foreground,
        segmentation.candidates,
        segmentation.body_bounds,
    )
    partial = "".join(item.recognition.digit or "?" for item in classified)

    if not classified:
        return ImageRecognition(
            image_name, "OCR_FAILED", None, None, prepared, segmentation,
            classified, decimal, "", None,
            "No plausible digit candidates remained after component and geometry filtering.",
        )
    if any(item.recognition.digit is None for item in classified):
        rejected = [
            str(item.candidate.index)
            for item in classified
            if item.recognition.digit is None
        ]
        reason = "Digit candidates rejected as ambiguous or weak: " + ", ".join(rejected)
        return ImageRecognition(
            image_name, "OCR_PARTIAL", None, None, prepared, segmentation,
            classified, decimal, partial, None, reason,
        )
    if decimal.status == "AMBIGUOUS":
        return ImageRecognition(
            image_name, "OCR_PARTIAL", None, None, prepared, segmentation,
            classified, decimal, partial, None,
            "Digits decoded, but decimal-point candidates imply conflicting positions.",
        )

    digits = "".join(item.recognition.digit or "" for item in classified)
    final = digits
    if decimal.status == "DETECTED" and decimal.position is not None:
        final = digits[:decimal.position] + "." + digits[decimal.position:]
    return ImageRecognition(
        image_name, "OCR_RESULT", None, None, prepared, segmentation,
        classified, decimal, partial, final, "",
    )


def recognize_image(image_path: Path, model, confidence_threshold: float = 0.25) -> ImageRecognition:
    """Use the existing YOLO checkpoint interface to crop one display, then run OCR v2."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read validation image: {image_path}")

    prediction = model.predict(
        source=image,
        conf=confidence_threshold,
        save=False,
        verbose=False,
    )[0]
    displays = []
    if prediction.boxes is not None:
        for box in prediction.boxes:
            if int(box.cls.item()) != 1:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf.item())
            displays.append((score, x1, y1, x2, y2))
    if not displays:
        return _empty_result(image_path.name, "YOLO returned no display detection.")

    score, x1, y1, x2, y2 = max(displays, key=lambda item: item[0])
    height, width = image.shape[:2]
    bounds = (
        max(0, x1),
        max(0, y1),
        min(width, x2),
        min(height, y2),
    )
    crop = image[bounds[1]:bounds[3], bounds[0]:bounds[2]]
    if crop.size == 0:
        return _empty_result(image_path.name, "YOLO display box produced an empty crop.")

    result = recognize_display_crop(crop, image_path.name)
    result.detection_confidence = score
    result.display_bbox = bounds
    if result.preprocessing is None:
        result.status = "NO_DISPLAY"
    return result
