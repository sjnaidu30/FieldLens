"""Aspect-preserving digit normalization and confidence-aware seven-segment decoding."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.fieldlens.recognition.classifier import DIGIT_MAP, SEGMENTS


@dataclass
class DigitRecognition:
    digit: str | None
    confidence: float
    segment_occupancy: dict[str, float]
    normalized_segment_strength: dict[str, float]
    activation_pattern: str
    best_template_cost: float
    template_margin: float
    aspect_ratio: float
    rejection_reason: str


def normalize_candidate(
    foreground: np.ndarray,
    target_size: tuple[int, int] = (128, 180),
) -> tuple[np.ndarray, tuple[int, int, int, int], float]:
    """Fit a tight foreground box into a padded canvas without changing aspect ratio."""
    if foreground is None or foreground.ndim != 2 or not np.any(foreground):
        raise ValueError("Candidate must contain foreground pixels.")
    ys, xs = np.nonzero(foreground)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    tight = (foreground[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    source_h, source_w = tight.shape
    natural_ratio = source_w / float(source_h)
    canvas_w, canvas_h = target_size
    padding = max(2, int(round(min(canvas_w, canvas_h) * 0.06)))
    scale = min(
        (canvas_w - 2 * padding) / source_w,
        (canvas_h - 2 * padding) / source_h,
    )
    resized_w = max(1, int(round(source_w * scale)))
    resized_h = max(1, int(round(source_h * scale)))
    resized = cv2.resize(
        tight,
        (resized_w, resized_h),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    left = (canvas_w - resized_w) // 2
    top = (canvas_h - resized_h) // 2
    canvas[top:top + resized_h, left:left + resized_w] = resized
    return canvas, (left, top, left + resized_w, top + resized_h), natural_ratio


def _sample_segment(
    normalized: np.ndarray,
    content_box: tuple[int, int, int, int],
    coords: tuple[float, float, float, float],
) -> float:
    left, top, right, bottom = content_box
    width = right - left
    height = bottom - top
    x1, y1, x2, y2 = coords
    shifts = ((0.0, 0.0), (-0.025, 0.0), (0.025, 0.0), (0.0, -0.02), (0.0, 0.02))
    values = []
    for dx, dy in shifts:
        sx1 = max(left, int(round(left + (x1 + dx) * width)))
        sx2 = min(right, int(round(left + (x2 + dx) * width)))
        sy1 = max(top, int(round(top + (y1 + dy) * height)))
        sy2 = min(bottom, int(round(top + (y2 + dy) * height)))
        if sx2 <= sx1 or sy2 <= sy1:
            values.append(0.0)
        else:
            values.append(float(np.count_nonzero(normalized[sy1:sy2, sx1:sx2])) / ((sx2 - sx1) * (sy2 - sy1)))
    return float(np.percentile(values, 75))


def _vertical_one_evidence(foreground: np.ndarray, aspect_ratio: float) -> float | None:
    """Return geometric support for a narrow 1, requiring vertical structure as well as shape."""
    if aspect_ratio > 0.30:
        return None

    ys, xs = np.nonzero(foreground)
    if xs.size == 0:
        return None
    tight = foreground[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    height, width = tight.shape
    if height < 12 or width < 2:
        return None

    row_active = np.any(tight, axis=1)
    upper_support = float(np.mean(row_active[:height // 2]))
    lower_support = float(np.mean(row_active[height // 2:]))
    vertical_coverage = float(np.mean(row_active))

    def longest_run(values: np.ndarray) -> int:
        runs = np.split(values, np.flatnonzero(~values))
        return max(
            (int(np.count_nonzero(run)) for run in runs if run.size and run[0]),
            default=0,
        )

    longest_vertical_run = max(
        (longest_run(tight[:, column]) for column in range(width)),
        default=0,
    )
    longest_horizontal_run = max(
        (longest_run(row) for row in tight),
        default=0,
    )
    if (
        upper_support < 0.55
        or lower_support < 0.55
        or vertical_coverage < 0.72
        or longest_vertical_run < 3 * max(1, longest_horizontal_run)
    ):
        return None

    support = min(
        1.0,
        vertical_coverage,
        upper_support * 2.0,
        lower_support * 2.0,
        longest_vertical_run / (3.0 * max(1, longest_horizontal_run)),
    )
    return round(0.55 + 0.35 * support, 5)


def classify_candidate(foreground: np.ndarray) -> DigitRecognition:
    """Match tolerant segment evidence to templates, rejecting weak or ambiguous patterns."""
    canvas, content_box, aspect_ratio = normalize_candidate(foreground)
    occupancy = {
        name: _sample_segment(canvas, content_box, coords)
        for name, coords in SEGMENTS.items()
    }
    values = np.asarray(list(occupancy.values()), dtype=np.float32)
    floor = float(np.percentile(values, 25))
    peak = float(np.max(values))
    contrast = peak - floor
    denominator = max(contrast, 0.08)
    strengths = {
        name: float(np.clip((score - floor) / denominator, 0.0, 1.0))
        for name, score in occupancy.items()
    }
    activation_pattern = "".join(
        name for name in SEGMENTS if strengths[name] >= 0.5
    )

    ranked = []
    for pattern, digit in DIGIT_MAP.items():
        cost = sum(
            abs(strengths[name] - float(name in pattern))
            for name in SEGMENTS
        ) / len(SEGMENTS)
        ranked.append((float(cost), digit))
    ranked.sort()
    best_cost, best_digit = ranked[0]
    margin = ranked[1][0] - best_cost
    confidence = float(np.clip(
        (1.0 - best_cost)
        * (0.5 + 0.5 * min(1.0, margin / 0.22))
        * min(1.0, peak / 0.28),
        0.0,
        1.0,
    ))

    vertical_one_confidence = _vertical_one_evidence(foreground, aspect_ratio)
    if vertical_one_confidence is not None:
        return DigitRecognition(
            digit="1",
            confidence=vertical_one_confidence,
            segment_occupancy={name: round(score, 5) for name, score in occupancy.items()},
            normalized_segment_strength={
                name: round(score, 5) for name, score in strengths.items()
            },
            activation_pattern="geometry:vertical-one",
            best_template_cost=round(best_cost, 5),
            template_margin=round(margin, 5),
            aspect_ratio=round(aspect_ratio, 5),
            rejection_reason="",
        )

    if peak < 0.08:
        reason = "insufficient foreground evidence"
    elif contrast < 0.06:
        reason = "segment evidence is not distinguishable from its floor"
    elif best_cost > 0.42:
        reason = "poor fit to all seven-segment templates"
    elif margin < 0.055:
        reason = "ambiguous between digit templates"
    else:
        reason = ""
    digit = best_digit if not reason else None
    return DigitRecognition(
        digit=digit,
        confidence=confidence,
        segment_occupancy={name: round(score, 5) for name, score in occupancy.items()},
        normalized_segment_strength={name: round(score, 5) for name, score in strengths.items()},
        activation_pattern=activation_pattern,
        best_template_cost=round(best_cost, 5),
        template_margin=round(margin, 5),
        aspect_ratio=round(aspect_ratio, 5),
        rejection_reason=reason,
    )
