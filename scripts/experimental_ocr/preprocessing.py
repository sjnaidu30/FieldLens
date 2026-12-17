"""Adaptive grayscale and foreground preparation for display crops."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class PreparedDisplay:
    gray: np.ndarray
    foreground: np.ndarray
    polarity: str
    adaptive_block_size: int
    foreground_ratio: float


def _adaptive_block_size(shape: tuple[int, int]) -> int:
    smallest = min(shape)
    if smallest < 3:
        raise ValueError("Display crop is too small to threshold.")
    block = min(61, max(7, int(round(smallest * 0.25))))
    if block % 2 == 0:
        block += 1
    if block >= smallest:
        block = smallest if smallest % 2 else smallest - 1
    if block < 3:
        raise ValueError("Display crop is too small to threshold.")
    return block


def _polarity_score(mask: np.ndarray) -> float:
    height, width = mask.shape
    ratio = float(np.count_nonzero(mask)) / mask.size
    if ratio <= 0.002 or ratio >= 0.75:
        return float("inf")

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        connectivity=8,
    )
    min_area = max(3, int(mask.size * 0.00003))
    tall_components = sum(
        1
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_HEIGHT] >= 0.18 * height
        and stats[index, cv2.CC_STAT_AREA] >= min_area
    )
    ratio_cost = abs(math.log(ratio / 0.14))
    structure_bonus = min(tall_components, 8) * 0.08
    no_structure_penalty = 0.8 if tall_components == 0 else 0.0
    return ratio_cost + no_structure_penalty - structure_bonus


def prepare_display(crop: np.ndarray) -> PreparedDisplay:
    """Enhance a detector crop and choose a plausible adaptive-threshold polarity."""
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        raise ValueError("Display crop must be a non-empty image.")
    if crop.ndim == 2:
        gray = crop.copy()
    elif crop.ndim == 3 and crop.shape[2] == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    elif crop.ndim == 3 and crop.shape[2] == 4:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Display crop must be grayscale, BGR, or BGRA.")

    if min(gray.shape) < 3:
        raise ValueError("Display crop is too small to preprocess.")

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(
        enhanced,
        d=5,
        sigmaColor=35,
        sigmaSpace=35,
    )
    denoised = cv2.medianBlur(denoised, 3)
    block_size = _adaptive_block_size(denoised.shape)

    dark_foreground = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        3,
    )
    light_foreground = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        3,
    )
    candidates = [
        ("dark_on_light", dark_foreground),
        ("light_on_dark", light_foreground),
    ]
    polarity, foreground = min(
        candidates,
        key=lambda item: _polarity_score(item[1]),
    )
    ratio = float(np.count_nonzero(foreground)) / foreground.size
    return PreparedDisplay(
        gray=denoised,
        foreground=foreground,
        polarity=polarity,
        adaptive_block_size=block_size,
        foreground_ratio=ratio,
    )


def background_normalized_adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    """Extract dark foreground from a preprocessed grayscale display ROI.

    The returned mask follows the production segmentation contract: foreground
    strokes are black and the background is white.
    """
    if (
        not isinstance(gray, np.ndarray)
        or gray.ndim != 2
        or 0 in gray.shape
        or gray.dtype != np.uint8
    ):
        raise ValueError("Grayscale display ROI must be a non-empty uint8 image.")

    smallest = min(gray.shape)
    if smallest < 3:
        raise ValueError("Display ROI is too small to threshold.")

    sigma = max(3.0, smallest * 0.08)
    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )
    background_level = float(np.median(background))
    normalized = np.clip(
        gray.astype(np.float32)
        * background_level
        / np.maximum(background.astype(np.float32), 1.0),
        0,
        255,
    ).astype(np.uint8)

    block_size = _adaptive_block_size(gray.shape)
    light_foreground = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        3,
    )
    return cv2.bitwise_not(light_foreground)
