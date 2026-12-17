"""Original-grayscale segment evidence for experimental digit candidates."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.fieldlens.recognition.classifier import DIGIT_MAP

from .geometry_classifier import (
    DEFAULT_CONFIG,
    GeometryClassification,
    _rect,
)
from .recognition import normalize_candidate


_SEGMENT_ORDER = tuple("abcdefg")
_MIN_TEMPLATE_MARGIN = 0.05
_RING_PADDING = 4


@dataclass(frozen=True)
class GrayscaleTemplateClassification:
    digit: str | None
    confidence: float
    segment_evidence: dict[str, float]
    activation_pattern: str
    best_template_cost: float
    template_margin: float
    rejection_reason: str
    decision_source: str


def original_grayscale_display_roi(crop: np.ndarray) -> np.ndarray:
    """Return the unenhanced grayscale ROI aligned with the production crop coordinates."""
    if (
        not isinstance(crop, np.ndarray)
        or crop.ndim not in (2, 3)
        or 0 in crop.shape
    ):
        raise ValueError("Display crop must be a non-empty image.")

    enlarged = cv2.resize(
        crop,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC,
    )
    if enlarged.ndim == 2:
        gray = enlarged
    elif enlarged.ndim == 3 and enlarged.shape[2] == 3:
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    elif enlarged.ndim == 3 and enlarged.shape[2] == 4:
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Display crop must be grayscale, BGR, or BGRA.")

    height, width = gray.shape
    roi = gray[
        int(height * 0.10):int(height * 0.99),
        int(width * 0.23):int(width * 0.98),
    ]
    if roi.size == 0:
        raise ValueError("Display crop produced an empty grayscale ROI.")
    return roi


def _normalized_grayscale(
    foreground: np.ndarray,
    grayscale: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int], float]:
    if (
        not isinstance(foreground, np.ndarray)
        or foreground.ndim != 2
        or 0 in foreground.shape
        or not np.issubdtype(foreground.dtype, np.number)
    ):
        raise ValueError("Foreground must be a non-empty 2D numeric mask.")
    if (
        not isinstance(grayscale, np.ndarray)
        or grayscale.ndim != 2
        or grayscale.shape != foreground.shape
        or not np.issubdtype(grayscale.dtype, np.number)
    ):
        raise ValueError("Grayscale candidate must match the foreground mask shape.")
    if not np.all(np.isfinite(foreground)) or not np.all(np.isfinite(grayscale)):
        raise ValueError("Candidate images contain non-finite values.")

    mask = foreground > 0
    if not np.any(mask):
        raise ValueError("Foreground mask contains no foreground pixels.")

    ys, xs = np.nonzero(mask)
    tight_gray = grayscale[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    _, content_box, _ = normalize_candidate(mask.astype(np.uint8) * 255)
    left, top, right, bottom = content_box
    canvas = np.full(
        (180, 128),
        float(np.percentile(tight_gray, 90)),
        dtype=np.float32,
    )
    resized = cv2.resize(
        tight_gray.astype(np.float32),
        (right - left, bottom - top),
        interpolation=cv2.INTER_CUBIC,
    )
    canvas[top:bottom, left:right] = resized
    intensity_range = float(
        np.percentile(tight_gray, 90) - np.percentile(tight_gray, 10)
    )
    return canvas, content_box, intensity_range


def _local_dark_contrast(
    grayscale: np.ndarray,
    content_box: tuple[int, int, int, int],
    box: tuple[int, int, int, int],
    intensity_range: float,
) -> float:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0

    left, top, right, bottom = content_box
    region = grayscale[y1:y2, x1:x2]
    ax = max(left, x1 - _RING_PADDING)
    bx = min(right, x2 + _RING_PADDING)
    ay = max(top, y1 - _RING_PADDING)
    by = min(bottom, y2 + _RING_PADDING)
    ring = grayscale[ay:by, ax:bx].copy()
    ring_mask = np.ones(ring.shape, dtype=bool)
    ring_mask[y1 - ay:y2 - ay, x1 - ax:x2 - ax] = False
    if not np.any(ring_mask):
        return 0.0

    background = float(np.percentile(ring[ring_mask], 75))
    stroke = float(np.percentile(region, 15))
    return float(np.clip(
        (background - stroke) / max(intensity_range, 1.0),
        0.0,
        1.0,
    ))


def measure_grayscale_segments(
    foreground: np.ndarray,
    grayscale: np.ndarray,
) -> dict[str, float]:
    """Measure local dark-stroke contrast at the geometry classifier's seven positions."""
    normalized, content_box, intensity_range = _normalized_grayscale(
        foreground,
        grayscale,
    )
    if intensity_range <= 1.0:
        return {name: 0.0 for name in _SEGMENT_ORDER}

    def measure(box: tuple[int, int, int, int]) -> float:
        return _local_dark_contrast(
            normalized,
            content_box,
            box,
            intensity_range,
        )

    def horizontal(
        x_bounds: tuple[float, float],
        centers: tuple[float, ...],
    ) -> float:
        best = 0.0
        for center in centers:
            for shift in (-0.025, 0.0, 0.025):
                y_center = min(0.98, max(0.02, center + shift))
                best = max(
                    best,
                    measure(_rect(
                        content_box,
                        x_bounds,
                        (y_center - 0.055, y_center + 0.055),
                    )),
                )
        return best

    def vertical(
        x_center: float,
        y_bounds: tuple[float, float],
    ) -> float:
        best = 0.0
        for x_shift in (-0.04, -0.02, 0.0, 0.02, 0.04):
            center = min(0.96, max(0.04, x_center + x_shift))
            for y_shift in (-0.015, 0.0, 0.015):
                start = min(0.90, max(0.02, y_bounds[0] + y_shift))
                end = min(0.98, max(start + 0.02, y_bounds[1] + y_shift))
                best = max(
                    best,
                    measure(_rect(
                        content_box,
                        (center - 0.05, center + 0.05),
                        (start, end),
                    )),
                )
        return best

    evidence = {
        "a": horizontal((0.25, 0.75), (0.09, 0.15, 0.21)),
        "g": horizontal((0.40, 0.60), (0.44, 0.50, 0.56)),
        "d": horizontal((0.25, 0.75), (0.79, 0.86, 0.93)),
        "b": vertical(0.82, (0.22, 0.40)),
        "c": vertical(0.82, (0.60, 0.78)),
        "f": vertical(0.18, (0.22, 0.40)),
        "e": vertical(0.18, (0.60, 0.78)),
    }
    return {name: float(evidence[name]) for name in _SEGMENT_ORDER}


def classify_grayscale_template(
    foreground: np.ndarray,
    grayscale: np.ndarray,
) -> GrayscaleTemplateClassification:
    """Rank complete digit templates from normalized active and inactive grayscale evidence."""
    evidence = measure_grayscale_segments(foreground, grayscale)
    grayscale_range = float(
        np.percentile(grayscale, 90) - np.percentile(grayscale, 10)
    )
    ranked = sorted(
        (
            sum(
                abs(evidence[name] - float(name in pattern))
                for name in _SEGMENT_ORDER
            ) / len(_SEGMENT_ORDER),
            digit,
        )
        for pattern, digit in DIGIT_MAP.items()
    )
    best_cost, best_digit = ranked[0]
    margin = ranked[1][0] - best_cost
    if grayscale_range <= 1.0:
        reason = "Insufficient grayscale contrast for a digit decision."
    elif best_cost > DEFAULT_CONFIG.max_template_cost:
        reason = "Poor fit to all seven-segment grayscale templates."
    elif margin < _MIN_TEMPLATE_MARGIN:
        reason = "Ambiguous between grayscale digit templates."
    else:
        reason = ""

    return GrayscaleTemplateClassification(
        digit=best_digit if not reason else None,
        confidence=float(np.clip(1.0 - best_cost, 0.0, 1.0)),
        segment_evidence={name: round(value, 5) for name, value in evidence.items()},
        activation_pattern="".join(
            name for name in _SEGMENT_ORDER if evidence[name] >= 0.5
        ),
        best_template_cost=round(best_cost, 5),
        template_margin=round(margin, 5),
        rejection_reason=reason,
        decision_source="grayscale_segment_evidence" if not reason else "rejected_grayscale_evidence",
    )


def classify_candidate_with_grayscale(
    foreground: np.ndarray,
    grayscale: np.ndarray,
    geometry_result: GeometryClassification,
) -> GeometryClassification:
    """Apply grayscale evidence to wide ones and confident five-rescue abstentions."""
    check_wide_one = (
        geometry_result.digit == "1"
        and geometry_result.activation_pattern == "geometry:vertical-one"
        and geometry_result.aspect_ratio > 0.30
    )
    check_abstained_five = (
        geometry_result.digit is None
        and geometry_result.decision_source == "geometry"
        and geometry_result.aspect_ratio >= 0.35
    )
    if not (check_wide_one or check_abstained_five):
        return geometry_result

    gray_result = classify_grayscale_template(foreground, grayscale)
    if check_abstained_five and gray_result.digit != "5":
        return geometry_result

    return replace(
        geometry_result,
        digit=gray_result.digit,
        confidence=gray_result.confidence,
        segment_evidence=gray_result.segment_evidence,
        activation_pattern=gray_result.activation_pattern,
        best_template_cost=gray_result.best_template_cost,
        template_margin=gray_result.template_margin,
        rejection_reason=gray_result.rejection_reason,
        decision_source=gray_result.decision_source,
    )
