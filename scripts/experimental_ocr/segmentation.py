"""Connected-component filtering and adaptive projection-based digit proposals."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DigitCandidate:
    index: int
    bbox: tuple[int, int, int, int]
    foreground: np.ndarray
    aspect_ratio: float
    density: float
    component_count: int
    quality: float
    split_by_valley: bool


@dataclass
class SegmentationResult:
    candidates: list[DigitCandidate]
    body_bounds: tuple[int, int, int, int] | None
    active_column_threshold: float
    gap_tolerance: int
    rejected_regions: list[dict[str, object]]


def _smooth_profile(profile: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(
        profile.astype(np.float32).reshape(1, -1),
        (0, 0),
        sigmaX=max(0.7, sigma),
    ).ravel()


def _component_filtered_mask(
    foreground: np.ndarray,
) -> tuple[np.ndarray, int]:
    height, width = foreground.shape
    binary = (foreground > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    cleaned = np.zeros_like(binary)
    minimum_area = max(3, int(binary.size * 0.00003))
    rejected = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < minimum_area or (h < 0.07 * height and w < 0.07 * height):
            rejected += 1
            continue
        cleaned[labels == label] = 255
    return cleaned, rejected


def _active_runs(active: np.ndarray, gap_tolerance: int) -> list[tuple[int, int]]:
    indices = np.flatnonzero(active)
    if indices.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for index_value in indices[1:]:
        index = int(index_value)
        if index - previous - 1 > gap_tolerance:
            runs.append((start, previous + 1))
            start = index
        previous = index
    runs.append((start, previous + 1))
    return runs


def _split_wide_run(
    profile: np.ndarray,
    run: tuple[int, int],
    body_height: int,
    depth: int = 0,
) -> list[tuple[tuple[int, int], bool]]:
    start, end = run
    width = end - start
    minimum_piece = max(3, int(round(body_height * 0.12)))
    if depth >= 3 or width <= body_height * 0.62:
        return [(run, False)]

    left = start + minimum_piece
    right = end - minimum_piece
    if right <= left:
        return [(run, False)]

    valley = left + int(np.argmin(profile[left:right]))
    left_peak = float(np.max(profile[start:valley])) if valley > start else 0.0
    right_peak = float(np.max(profile[valley:end])) if end > valley else 0.0
    smaller_peak = min(left_peak, right_peak)
    valley_value = float(profile[valley])
    if smaller_peak <= 0 or valley_value > 0.42 * smaller_peak:
        return [(run, False)]

    first = _split_wide_run(profile, (start, valley), body_height, depth + 1)
    second = _split_wide_run(profile, (valley, end), body_height, depth + 1)
    return [(piece, True) for piece, _ in first + second]


def segment_candidates(foreground: np.ndarray) -> SegmentationResult:
    """Propose plausible digit regions without forcing a known digit count."""
    if (
        foreground is None
        or not isinstance(foreground, np.ndarray)
        or foreground.ndim != 2
        or 0 in foreground.shape
    ):
        raise ValueError("Foreground mask must be a non-empty 2D image.")

    height, width = foreground.shape
    cleaned, rejected_components = _component_filtered_mask(foreground)
    row_profile = _smooth_profile(
        cleaned.sum(axis=1),
        sigma=max(0.7, height * 0.008),
    )
    row_threshold = max(0.015 * width, 0.06 * float(row_profile.max()))
    active_rows = np.flatnonzero(row_profile >= row_threshold)
    if active_rows.size == 0:
        return SegmentationResult([], None, 0.0, 0, [])

    vertical_padding = max(1, int(round(height * 0.02)))
    y0 = max(0, int(active_rows[0]) - vertical_padding)
    y1 = min(height, int(active_rows[-1]) + 1 + vertical_padding)
    body_height = y1 - y0
    body = cleaned[y0:y1, :]

    close_length = max(1, int(round(body_height * 0.012)))
    if close_length > 1:
        kernel = np.ones((close_length, 1), dtype=np.uint8)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, kernel)

    column_profile = _smooth_profile(
        body.sum(axis=0),
        sigma=max(0.7, body_height * 0.01),
    )
    peak = float(column_profile.max())
    threshold = max(0.025 * body_height, 0.08 * peak)
    gap_tolerance = max(1, int(round(body_height * 0.025)))
    runs = _active_runs(column_profile >= threshold, gap_tolerance)

    split_runs: list[tuple[tuple[int, int], bool]] = []
    for run in runs:
        split_runs.extend(_split_wide_run(column_profile, run, body_height))

    candidates: list[DigitCandidate] = []
    rejected_regions: list[dict[str, object]] = [
        {"reason": "small_or_fragment_component", "count": rejected_components}
    ] if rejected_components else []
    for run, split in split_runs:
        x0, x1 = run
        region = body[:, x0:x1]
        ys, xs = np.nonzero(region)
        if xs.size == 0:
            continue
        actual_height = int(ys.max() - ys.min() + 1)
        actual_width = int(xs.max() - xs.min() + 1)
        area = int(xs.size)
        density = area / float(region.size)
        aspect_ratio = actual_width / max(1, actual_height)
        height_fraction = actual_height / float(body_height)
        min_area = max(6, int(0.008 * actual_width * actual_height))
        plausible = (
            area >= min_area
            and height_fraction >= 0.38
            and 0.04 <= aspect_ratio <= 1.35
            and 0.012 <= density <= 0.72
        )
        if not plausible:
            rejected_regions.append({
                "bbox": [int(x0), int(y0), int(x1), int(y1)],
                "reason": "low_digit_geometry_or_density",
                "aspect_ratio": round(aspect_ratio, 4),
                "density": round(density, 4),
                "height_fraction": round(height_fraction, 4),
            })
            continue

        component_count = cv2.connectedComponents(
            (region > 0).astype(np.uint8),
            connectivity=8,
        )[0] - 1
        quality = min(1.0, height_fraction) * (1.0 - min(0.8, abs(density - 0.25)))
        candidates.append(DigitCandidate(
            index=0,
            bbox=(int(x0), int(y0), int(x1), int(y1)),
            foreground=region.copy(),
            aspect_ratio=float(aspect_ratio),
            density=float(density),
            component_count=int(component_count),
            quality=float(quality),
            split_by_valley=split,
        ))

    candidates.sort(key=lambda candidate: candidate.bbox[0])
    for index, candidate in enumerate(candidates, start=1):
        candidate.index = index
    return SegmentationResult(
        candidates=candidates,
        body_bounds=(0, int(y0), int(width), int(y1)),
        active_column_threshold=float(threshold),
        gap_tolerance=gap_tolerance,
        rejected_regions=rejected_regions,
    )
