"""Independent connected-component decimal-point detection."""

from dataclasses import dataclass

import cv2
import numpy as np

from .segmentation import DigitCandidate


@dataclass
class DecimalDetection:
    position: int | None
    status: str
    confidence: float
    candidates: list[dict[str, object]]
    reason: str


def detect_decimal_point(
    foreground: np.ndarray,
    digits: list[DigitCandidate],
    body_bounds: tuple[int, int, int, int] | None,
) -> DecimalDetection:
    """Find compact lower-band components and associate them to the preceding digit."""
    if body_bounds is None or not digits:
        return DecimalDetection(None, "UNRESOLVED", 0.0, [], "No digit body is available.")

    _, body_y0, _, body_y1 = body_bounds
    body_height = max(1, body_y1 - body_y0)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        (foreground > 0).astype(np.uint8),
        connectivity=8,
    )
    min_size = max(2, int(round(body_height * 0.035)))
    max_size = max(min_size + 1, int(round(body_height * 0.24)))
    max_area = max(5, int(round(body_height * body_height * 0.05)))
    proposals = []

    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        center_x, center_y = map(float, centroids[label])
        if not (min_size <= width <= max_size and min_size <= height <= max_size):
            continue
        if area > max_area or center_y < body_y0 + 0.58 * body_height:
            continue
        aspect = width / float(height)
        if not 0.45 <= aspect <= 2.2:
            continue

        preceding = [
            (index, digit)
            for index, digit in enumerate(digits, start=1)
            if center_x >= digit.bbox[0] + 0.52 * (digit.bbox[2] - digit.bbox[0])
        ]
        if not preceding:
            continue
        position, digit = preceding[-1]
        next_digit = digits[position] if position < len(digits) else None
        if next_digit is not None and center_x >= next_digit.bbox[0] + 0.5 * (next_digit.bbox[2] - next_digit.bbox[0]):
            position += 1
        if position < 1 or position > len(digits):
            continue

        compactness = min(aspect, 1.0 / aspect)
        relative_area = area / float(body_height * body_height)
        confidence = float(np.clip(compactness * (1.0 - min(relative_area * 8.0, 0.6)), 0.0, 1.0))
        proposals.append({
            "bbox": [x, y, x + width, y + height],
            "position": int(position),
            "confidence": round(confidence, 4),
            "area": area,
        })

    if not proposals:
        return DecimalDetection(None, "NONE", 0.0, [], "No compact lower-band component matched a decimal candidate.")
    positions = {int(item["position"]) for item in proposals}
    if len(positions) != 1 or len(proposals) > 2:
        return DecimalDetection(None, "AMBIGUOUS", 0.0, proposals, "Multiple components imply conflicting decimal placements.")
    best = max(proposals, key=lambda item: float(item["confidence"]))
    return DecimalDetection(
        position=int(best["position"]),
        status="DETECTED",
        confidence=float(best["confidence"]),
        candidates=proposals,
        reason="A compact lower-band component was associated with the preceding digit.",
    )
