from typing import Mapping

import cv2
import numpy as np


SEGMENTS: Mapping[str, tuple[float, float, float, float]] = {
    "a": (0.15, 0.00, 0.85, 0.16),
    "b": (0.65, 0.10, 0.83, 0.38),
    "c": (0.65, 0.52, 0.83, 0.80),
    "d": (0.25, 0.78, 0.75, 0.95),
    "e": (0.05, 0.55, 0.22, 0.82),
    "f": (0.05, 0.18, 0.22, 0.45),
    "g": (0.20, 0.38, 0.80, 0.54),
}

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


def classify_digit(
    image: np.ndarray,
    threshold: float = 0.25,
) -> tuple[str, dict[str, float]]:
    if (
        image is None
        or not hasattr(image, "shape")
        or len(image.shape) != 2
        or 0 in image.shape
    ):
        raise ValueError("Digit image must be a non-empty 2D array")

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    height, width = binary.shape
    active_segments: list[str] = []
    scores: dict[str, float] = {}

    for name, (x1, y1, x2, y2) in SEGMENTS.items():
        left = int(x1 * width)
        top = int(y1 * height)
        right = int(x2 * width)
        bottom = int(y2 * height)
        region = binary[top:bottom, left:right]
        if region.size == 0:
            raise ValueError(f"Empty segment region: {name}")
        occupancy = np.count_nonzero(region) / region.size
        scores[name] = float(occupancy)
        segment_threshold = 0.40 if name == "g" else threshold
        if occupancy >= segment_threshold:
            active_segments.append(name)

    pattern = frozenset(active_segments)
    digit = DIGIT_MAP.get(pattern)

    if digit is None:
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

    return digit or "?", scores
