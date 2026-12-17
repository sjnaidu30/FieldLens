"""Geometry-aware seven-segment classification for production digit candidates."""

from dataclasses import dataclass, replace
from typing import Sequence

import cv2
import numpy as np

from src.fieldlens.recognition.classifier import DIGIT_MAP
from .recognition import normalize_candidate


@dataclass(frozen=True)
class GeometryClassifierConfig:
    """Decision parameters for the isolated segment-evidence classifier."""

    max_template_cost: float = 0.42
    min_template_margin: float = 0.055
    one_score_threshold: float = 0.66
    min_relative_height: float = 0.55
    min_foreground_density: float = 0.06
    min_confidence: float = 0.52


@dataclass(frozen=True)
class GeometryClassification:
    """A digit decision and the evidence used to accept or reject it."""

    digit: str | None
    confidence: float
    segment_evidence: dict[str, float]
    activation_pattern: str
    best_template_cost: float
    template_margin: float
    aspect_ratio: float
    vertical_one_score: float
    rejection_reason: str
    decision_source: str = "geometry"


DEFAULT_CONFIG = GeometryClassifierConfig()
_SEGMENT_ORDER = tuple("abcdefg")
_SEGMENT_WEIGHTS = {
    "a": 1.0,
    "b": 1.0,
    "c": 1.0,
    "d": 1.0,
    "e": 1.0,
    "f": 1.0,
    "g": 1.6,
}


def _tight_foreground(foreground: np.ndarray) -> np.ndarray:
    if (
        not isinstance(foreground, np.ndarray)
        or foreground.ndim != 2
        or 0 in foreground.shape
        or not np.issubdtype(foreground.dtype, np.number)
    ):
        raise ValueError("Foreground must be a non-empty 2D numeric mask.")
    if not np.all(np.isfinite(foreground)):
        raise ValueError("Foreground mask contains non-finite values.")

    binary = (foreground > 0).astype(np.uint8)
    if not np.any(binary):
        raise ValueError("Foreground mask contains no foreground pixels.")

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    largest_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    minimum_area = max(
        3,
        int(round(largest_area * 0.01)),
        int(round(binary.size * 0.00002)),
    )
    cleaned = np.zeros_like(binary)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        has_stroke_extent = (
            height >= 0.04 * binary.shape[0]
            or width >= 0.04 * binary.shape[0]
        )
        if area >= minimum_area or has_stroke_extent:
            cleaned[labels == label] = 1

    ys, xs = np.nonzero(cleaned)
    if xs.size == 0:
        return cleaned
    return cleaned[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _rect(
    content_box: tuple[int, int, int, int],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> tuple[int, int, int, int]:
    left, top, right, bottom = content_box
    width = right - left
    height = bottom - top
    x1 = max(left, left + int(round(x_bounds[0] * width)))
    x2 = min(right, left + int(round(x_bounds[1] * width)))
    y1 = max(top, top + int(round(y_bounds[0] * height)))
    y2 = min(bottom, top + int(round(y_bounds[1] * height)))
    return x1, y1, x2, y2


def _stroke_support(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = mask[y1:y2, x1:x2] > 0
    density = float(np.mean(region))
    across_stroke = np.any(region, axis=0)
    continuity = float(np.mean(across_stroke))
    return 0.70 * density + 0.30 * continuity


def _horizontal_evidence(
    mask: np.ndarray,
    content_box: tuple[int, int, int, int],
    x_bounds: tuple[float, float],
    centers: Sequence[float],
) -> float:
    best = 0.0
    for center in centers:
        for shift in (-0.025, 0.0, 0.025):
            y_center = min(0.98, max(0.02, center + shift))
            y_bounds = (y_center - 0.055, y_center + 0.055)
            best = max(
                best,
                _stroke_support(mask, _rect(content_box, x_bounds, y_bounds)),
            )
    return best


def _vertical_evidence(
    mask: np.ndarray,
    content_box: tuple[int, int, int, int],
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
                _stroke_support(
                    mask,
                    _rect(
                        content_box,
                        (center - 0.05, center + 0.05),
                        (start, end),
                    ),
                ),
            )
    return best


def _measure_segments(
    mask: np.ndarray,
    content_box: tuple[int, int, int, int],
) -> dict[str, float]:
    evidence = {
        "a": _horizontal_evidence(
            mask, content_box, (0.25, 0.75), (0.09, 0.15, 0.21)
        ),
        # The middle segment is sampled only through the center, avoiding side-stroke overlap.
        "g": _horizontal_evidence(
            mask, content_box, (0.40, 0.60), (0.44, 0.50, 0.56)
        ),
        "d": _horizontal_evidence(
            mask, content_box, (0.25, 0.75), (0.79, 0.86, 0.93)
        ),
        "b": _vertical_evidence(mask, content_box, 0.82, (0.22, 0.40)),
        "c": _vertical_evidence(mask, content_box, 0.82, (0.60, 0.78)),
        "f": _vertical_evidence(mask, content_box, 0.18, (0.22, 0.40)),
        "e": _vertical_evidence(mask, content_box, 0.18, (0.60, 0.78)),
    }
    return {
        name: float(np.clip((value - 0.12) / 0.50, 0.0, 1.0))
        for name, value in evidence.items()
    }


def _longest_run(values: np.ndarray) -> int:
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def _vertical_one_score(
    foreground: np.ndarray,
    aspect_ratio: float,
    reference_height: float,
) -> tuple[float, bool]:
    height, width = foreground.shape
    ys, xs = np.nonzero(foreground)
    points = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    covariance = np.cov(points, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    major = max(float(eigenvalues[-1]), 1e-8)
    elongation = 1.0 - min(1.0, float(np.sqrt(max(0.0, eigenvalues[0]) / major)))

    row_active = np.count_nonzero(foreground, axis=1) >= max(1, int(round(width * 0.025)))
    row_coverage = float(np.mean(row_active))
    midpoint = max(1, height // 2)
    upper_support = float(np.mean(row_active[:midpoint]))
    lower_support = float(np.mean(row_active[midpoint:]))
    vertical_run = _longest_run(row_active) / float(height)
    slenderness = float(np.exp(-aspect_ratio / 0.34))
    height_support = min(1.0, height / reference_height)
    area_support = min(
        1.0,
        float(np.count_nonzero(foreground)) / max(1.0, reference_height**2 * 0.025),
    )

    score = (
        0.35 * elongation
        + 0.25 * slenderness
        + 0.15 * min(upper_support, lower_support)
        + 0.15 * row_coverage
        + 0.10 * vertical_run
    ) * min(height_support / 0.70, area_support)
    supported = (
        min(upper_support, lower_support) >= 0.50
        and row_coverage >= 0.65
        and vertical_run >= 0.25
        and area_support >= 0.70
    )
    return float(np.clip(score, 0.0, 1.0)), supported


def classify_candidate(
    foreground: np.ndarray,
    reference_height: float | None = None,
    config: GeometryClassifierConfig = DEFAULT_CONFIG,
) -> GeometryClassification:
    """Classify a binary foreground candidate, rejecting weak or ambiguous evidence."""
    tight = _tight_foreground(foreground)
    if tight.size == 0 or not np.any(tight):
        return GeometryClassification(
            None, 0.0, {}, "", 1.0, 0.0, 0.0, 0.0,
            "No reliable foreground components remain.",
        )

    height, width = tight.shape
    aspect_ratio = width / float(height)
    reference = float(reference_height or height)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("Reference height must be a finite positive number.")
    if height / reference < config.min_relative_height:
        return GeometryClassification(
            None, 0.0, {}, "", 1.0, 0.0, aspect_ratio, 0.0,
            "Candidate is too short relative to the digit group.",
        )
    foreground_density = float(np.mean(tight))
    if foreground_density < config.min_foreground_density:
        return GeometryClassification(
            None, 0.0, {}, "", 1.0, 0.0, aspect_ratio, 0.0,
            "Foreground is too sparse to support a digit decision.",
        )

    vertical_one_score, vertical_one_supported = _vertical_one_score(
        tight,
        aspect_ratio,
        reference,
    )
    if (
        vertical_one_supported
        and vertical_one_score >= config.one_score_threshold
    ):
        return GeometryClassification(
            "1",
            vertical_one_score,
            {},
            "geometry:vertical-one",
            0.0,
            1.0,
            aspect_ratio,
            vertical_one_score,
            "",
        )

    mask, content_box, _ = normalize_candidate(tight * 255)
    strengths = _measure_segments(mask > 0, content_box)
    activation_pattern = "".join(
        name for name in _SEGMENT_ORDER if strengths[name] >= 0.5
    )

    ranked: list[tuple[float, str]] = []
    for pattern, digit in DIGIT_MAP.items():
        total_weight = sum(_SEGMENT_WEIGHTS.values())
        cost = sum(
            _SEGMENT_WEIGHTS[name]
            * abs(strengths[name] - float(name in pattern))
            for name in _SEGMENT_ORDER
        ) / total_weight
        ranked.append((float(cost), digit))
    ranked.sort()
    best_cost, best_digit = ranked[0]
    margin = ranked[1][0] - best_cost
    confidence = float(np.clip(
        (1.0 - best_cost) * min(1.0, margin / 0.20),
        0.0,
        1.0,
    ))

    if best_cost > config.max_template_cost:
        reason = "Poor fit to all seven-segment templates."
    elif margin < config.min_template_margin:
        reason = "Ambiguous between digit templates."
    elif confidence < config.min_confidence:
        reason = "Segment evidence confidence is too low."
    else:
        reason = ""
    return GeometryClassification(
        best_digit if not reason else None,
        confidence,
        {name: round(value, 5) for name, value in strengths.items()},
        activation_pattern,
        round(best_cost, 5),
        round(margin, 5),
        round(aspect_ratio, 5),
        round(vertical_one_score, 5),
        reason,
    )


def classify_candidates(
    candidates: Sequence[np.ndarray],
    config: GeometryClassifierConfig = DEFAULT_CONFIG,
) -> list[GeometryClassification]:
    """Classify a left-to-right candidate group using its median height as context."""
    if not candidates:
        return []
    heights = []
    for candidate in candidates:
        if (
            not isinstance(candidate, np.ndarray)
            or candidate.ndim != 2
            or 0 in candidate.shape
            or not np.any(candidate > 0)
        ):
            raise ValueError("Every candidate must be a non-empty 2D foreground mask.")
        ys = np.nonzero(candidate > 0)[0]
        heights.append(float(ys.max() - ys.min() + 1))
    reference_height = float(np.median(heights))
    return [
        classify_candidate(candidate, reference_height, config)
        for candidate in candidates
    ]


def reconcile_boundary_decision(
    geometry_result: GeometryClassification,
    production_digit: str,
    touches_roi_boundary: bool,
) -> GeometryClassification:
    """Use production evidence conservatively when an edge crop disagrees."""
    if not touches_roi_boundary or geometry_result.digit is None:
        return geometry_result
    if production_digit == geometry_result.digit:
        return geometry_result
    if production_digit in "0123456789":
        return replace(
            geometry_result,
            digit=production_digit,
            decision_source="production_boundary_fallback",
        )
    return replace(
        geometry_result,
        digit=None,
        rejection_reason="Boundary candidate has no corroborating production pattern.",
        decision_source="rejected_boundary_disagreement",
    )
