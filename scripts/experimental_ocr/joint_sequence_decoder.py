"""Joint grayscale seven-segment cell and sequence decoder."""

from dataclasses import dataclass
from math import log, sqrt
from typing import Sequence

import cv2
import numpy as np


DIGIT_SEGMENTS = {
    "0": frozenset("abcdef"),
    "1": frozenset("bc"),
    "2": frozenset("abdeg"),
    "3": frozenset("abcdg"),
    "4": frozenset("bcfg"),
    "5": frozenset("acdfg"),
    "6": frozenset("acdefg"),
    "7": frozenset("abc"),
    "8": frozenset("abcdefg"),
    "9": frozenset("abcdfg"),
}

_SEGMENT_BOXES = {
    "a": (0.20, 0.07, 0.80, 0.18),
    "b": (0.79, 0.16, 0.92, 0.44),
    "c": (0.79, 0.56, 0.92, 0.84),
    "d": (0.20, 0.82, 0.80, 0.93),
    "e": (0.08, 0.56, 0.21, 0.84),
    "f": (0.08, 0.16, 0.21, 0.44),
    "g": (0.20, 0.445, 0.80, 0.555),
}
_BACKGROUND_BOXES = {
    "a": ((0.22, 0.20, 0.78, 0.40),),
    "b": ((0.27, 0.20, 0.72, 0.42),),
    "c": ((0.27, 0.58, 0.72, 0.80),),
    "d": ((0.22, 0.60, 0.78, 0.80),),
    "e": ((0.27, 0.58, 0.72, 0.80),),
    "f": ((0.27, 0.20, 0.72, 0.42),),
    "g": (
        (0.22, 0.20, 0.78, 0.40),
        (0.22, 0.60, 0.78, 0.80),
    ),
}
_PATTERN_TRIAL_PENALTY = log(len(DIGIT_SEGMENTS))


@dataclass(frozen=True)
class JointDecoderConfig:
    """Bounds for grayscale cell geometry and sequence search."""

    band_height_fractions: tuple[float, ...] = (
        0.20, 0.27, 0.34, 0.41, 0.48, 0.55, 0.62, 0.69, 0.76, 0.82,
    )
    cell_width_height_ratios: tuple[float, ...] = (
        0.38, 0.46, 0.54, 0.62, 0.70, 0.78,
    )
    interdigit_gap_width_ratios: tuple[float, ...] = (
        0.04, 0.12, 0.20, 0.28, 0.36, 0.44,
    )
    max_bands: int = 5
    max_digits: int = 12
    max_alternatives: int = 8
    minimum_score_margin: float = 0.02


@dataclass(frozen=True)
class SequenceHypothesis:
    reading: str
    normalized_score: float
    digit_bounds: tuple[tuple[int, int], ...]
    cell_log_evidence: tuple[float, ...]
    band: tuple[int, int]
    cell_width: int
    target_gap: int
    foreground_recall: float
    foreground_precision: float
    unexplained_foreground_fraction: float
    unsupported_cell_fraction: float
    spacing_consistency: float


@dataclass(frozen=True)
class JointDecodeResult:
    reading: str | None
    ambiguous: bool
    hypotheses: tuple[SequenceHypothesis, ...]


@dataclass(frozen=True)
class _CellOption:
    digit: str
    log_evidence: float


@dataclass(frozen=True)
class _Path:
    reading: str
    positions: tuple[int, ...]
    cell_log_evidence: tuple[float, ...]
    log_evidence: float


@dataclass(frozen=True)
class _ReconstructionEvidence:
    foreground: np.ndarray
    total_foreground: float


@dataclass(frozen=True)
class _ReconstructionScore:
    normalized_score: float
    foreground_recall: float
    foreground_precision: float
    unexplained_foreground_fraction: float
    unsupported_cell_fraction: float
    spacing_consistency: float


def _integral_images(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = gray.astype(np.float64)
    integral = np.pad(values.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    squared = np.pad((values * values).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    return integral, squared


def _rect_sum(integral: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    return float(
        integral[y2, x2]
        - integral[y1, x2]
        - integral[y2, x1]
        + integral[y1, x1]
    )


def _rect_stats(
    integral: np.ndarray,
    squared: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[float, float, int]:
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return 0.0, 1.0, 0
    mean = _rect_sum(integral, box) / area
    variance = max(0.0, _rect_sum(squared, box) / area - mean * mean)
    return mean, sqrt(variance), area


def _pixel_box(
    cell: tuple[int, int, int, int],
    relative: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    x, y, width, height = cell
    rx1, ry1, rx2, ry2 = relative
    x1 = x + int(round(rx1 * width))
    y1 = y + int(round(ry1 * height))
    x2 = x + int(round(rx2 * width))
    y2 = y + int(round(ry2 * height))
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def _segment_contrasts(
    integral: np.ndarray,
    squared: np.ndarray,
    cell: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    contrasts = []
    noise = []
    for name in "abcdefg":
        core = _pixel_box(cell, _SEGMENT_BOXES[name])
        core_mean, _, _ = _rect_stats(integral, squared, core)
        reference_stats = [
            _rect_stats(integral, squared, _pixel_box(cell, reference))
            for reference in _BACKGROUND_BOXES[name]
        ]
        reference_area = sum(area for _, _, area in reference_stats)
        if reference_area <= 0:
            contrasts.append(0.0)
            noise.append(1.0)
            continue
        background = sum(mean * area for mean, _, area in reference_stats) / reference_area
        background_variance = sum(
            (std * std + (mean - background) ** 2) * area
            for mean, std, area in reference_stats
        ) / reference_area
        contrasts.append(background - core_mean)
        noise.append(max(1.0, sqrt(background_variance)))
    return np.asarray(contrasts, dtype=np.float64), np.asarray(noise, dtype=np.float64)


def _cell_options(
    integral: np.ndarray,
    squared: np.ndarray,
    cell: tuple[int, int, int, int],
) -> tuple[_CellOption, ...]:
    contrasts, noise = _segment_contrasts(integral, squared, cell)
    weights = 1.0 / np.square(noise)
    null_loss = float(np.sum(np.square(contrasts / noise)))
    options = []
    for digit, active in DIGIT_SEGMENTS.items():
        active_indices = [index for index, name in enumerate("abcdefg") if name in active]
        active_weights = weights[active_indices]
        amplitude = max(
            0.0,
            float(np.sum(active_weights * contrasts[active_indices]) / np.sum(active_weights)),
        )
        predicted = np.zeros(7, dtype=np.float64)
        predicted[active_indices] = amplitude
        loss = float(np.sum(np.square((contrasts - predicted) / noise)))
        log_likelihood_ratio = 0.5 * (null_loss - loss)
        adjusted_score = log_likelihood_ratio - _PATTERN_TRIAL_PENALTY
        if adjusted_score > 0:
            options.append(_CellOption(digit, adjusted_score))
    return tuple(sorted(options, key=lambda option: option.log_evidence, reverse=True))


def _candidate_bands(
    gray: np.ndarray,
    config: JointDecoderConfig,
) -> tuple[tuple[int, int], ...]:
    height, width = gray.shape
    if height < 12 or width < 12:
        return ()
    row_edges = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=0)), axis=1)
    excess_edges = np.maximum(0.0, row_edges - float(np.median(row_edges)))
    cumulative = np.concatenate(([0.0], np.cumsum(excess_edges)))
    candidates: list[tuple[float, int, int]] = []
    for fraction in config.band_height_fractions:
        band_height = int(round(height * fraction))
        if band_height < 12 or band_height >= height:
            continue
        energies = (
            cumulative[band_height:] - cumulative[:-band_height]
        ) / sqrt(float(band_height))
        if energies.size == 0:
            continue
        positions = np.argsort(energies)[::-1]
        retained: list[int] = []
        for top in positions:
            top = int(top)
            if all(abs(top - other) >= max(4, band_height // 3) for other in retained):
                retained.append(top)
                candidates.append((float(energies[top]), top, band_height))
                if len(retained) == 2:
                    break

    candidates.sort(reverse=True)
    bands: list[tuple[int, int]] = []
    for _, top, band_height in candidates:
        candidate = (top, top + band_height)
        overlaps = False
        for existing_top, existing_bottom in bands:
            intersection = max(0, min(candidate[1], existing_bottom) - max(candidate[0], existing_top))
            smaller = min(candidate[1] - candidate[0], existing_bottom - existing_top)
            if smaller and intersection / smaller >= 0.75:
                overlaps = True
                break
        if not overlaps:
            bands.append(candidate)
        if len(bands) >= config.max_bands:
            break
    return tuple(bands)


def _retain_paths(paths: Sequence[_Path], limit: int = 3) -> list[_Path]:
    best_by_reading: dict[str, _Path] = {}
    for path in paths:
        previous = best_by_reading.get(path.reading)
        if previous is None or path.log_evidence > previous.log_evidence:
            best_by_reading[path.reading] = path
    return sorted(
        best_by_reading.values(),
        key=lambda path: path.log_evidence,
        reverse=True,
    )[:limit]


def _odd_kernel_size(size: int) -> int:
    return max(3, size if size % 2 else size + 1)


def _foreground_evidence(
    gray: np.ndarray,
    band: tuple[int, int],
    cell_width: int,
) -> _ReconstructionEvidence:
    top, bottom = band
    band_gray = np.clip(gray[top:bottom], 0, 255).astype(np.uint8)
    kernel = np.ones(
        (
            _odd_kernel_size(max(3, int(round((bottom - top) * 0.16)))),
            _odd_kernel_size(max(3, int(round(cell_width * 0.30)))),
        ),
        dtype=np.uint8,
    )
    local_background = cv2.dilate(
        band_gray,
        kernel,
        borderType=cv2.BORDER_REPLICATE,
    )
    contrast = np.maximum(
        local_background.astype(np.float64) - band_gray.astype(np.float64),
        0.0,
    )
    positive = contrast[contrast > 0]
    if positive.size == 0:
        foreground = np.zeros_like(contrast)
    else:
        scale = float(np.quantile(positive, 0.95))
        foreground = (
            np.clip(contrast / scale, 0.0, 1.0)
            if scale > 0
            else np.zeros_like(contrast)
        )
    return _ReconstructionEvidence(
        foreground,
        float(np.sum(foreground)),
    )


def _rasterize_sequence(
    reading: str,
    digit_bounds: tuple[tuple[int, int], ...],
    band: tuple[int, int],
    cell_width: int,
    image_width: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    top, bottom = band
    band_height = bottom - top
    full_mask = np.zeros((band_height, image_width), dtype=np.float64)
    cell_masks = []
    for digit, (x1, _) in zip(reading, digit_bounds):
        cell_mask = np.zeros_like(full_mask)
        cell = (x1, top, cell_width, band_height)
        for segment in DIGIT_SEGMENTS[digit]:
            x1, y1, x2, y2 = _pixel_box(cell, _SEGMENT_BOXES[segment])
            x1 = max(0, x1)
            x2 = min(image_width, x2)
            y1 = max(0, y1 - top)
            y2 = min(band_height, y2 - top)
            if x2 > x1 and y2 > y1:
                cell_mask[y1:y2, x1:x2] = 1.0
        full_mask = np.maximum(full_mask, cell_mask)
        cell_masks.append(cell_mask)
    return full_mask, tuple(cell_masks)


def _harmonic_mean(values: Sequence[float]) -> float:
    if not values or any(value <= 0 for value in values):
        return 0.0
    return len(values) / sum(1.0 / value for value in values)


def _score_reconstruction(
    hypothesis: SequenceHypothesis,
    evidence: _ReconstructionEvidence,
) -> _ReconstructionScore:
    mask, cell_masks = _rasterize_sequence(
        hypothesis.reading,
        hypothesis.digit_bounds,
        hypothesis.band,
        hypothesis.cell_width,
        evidence.foreground.shape[1],
    )
    predicted_foreground = float(np.sum(mask))
    if evidence.total_foreground <= 0 or predicted_foreground <= 0:
        return _ReconstructionScore(0.0, 0.0, 0.0, 1.0, 1.0, 0.0)

    intersection = float(np.sum(evidence.foreground * mask))
    recall = min(1.0, intersection / evidence.total_foreground)
    precision = min(1.0, intersection / predicted_foreground)
    cell_support = []
    for cell_mask in cell_masks:
        cell_area = float(np.sum(cell_mask))
        supported_area = float(np.sum(evidence.foreground * cell_mask))
        cell_support.append(
            min(1.0, supported_area / cell_area) if cell_area > 0 else 0.0
        )
    unsupported_cell_fraction = (
        float(np.mean([1.0 - support for support in cell_support]))
        if cell_support
        else 1.0
    )

    positions = [left for left, _ in hypothesis.digit_bounds]
    step = max(2, hypothesis.cell_width // 8)
    spacing_sigma = max(float(step), hypothesis.cell_width * 0.15)
    spacing_z = [
        (
            right - left - hypothesis.cell_width - hypothesis.target_gap
        ) / spacing_sigma
        for left, right in zip(positions, positions[1:])
    ]
    spacing_consistency = (
        float(np.exp(-0.5 * np.mean(np.square(spacing_z))))
        if spacing_z
        else 1.0
    )
    score = _harmonic_mean(
        (recall, precision, 1.0 - unsupported_cell_fraction, spacing_consistency)
    )
    return _ReconstructionScore(
        score,
        recall,
        precision,
        1.0 - recall,
        unsupported_cell_fraction,
        spacing_consistency,
    )


def _decode_geometry(
    gray: np.ndarray,
    integral: np.ndarray,
    squared: np.ndarray,
    band: tuple[int, int],
    cell_width: int,
    gap_ratio: float,
    position_penalty: float,
    config: JointDecoderConfig,
) -> list[SequenceHypothesis]:
    top, bottom = band
    band_height = bottom - top
    width = gray.shape[1]
    if cell_width >= width:
        return []
    target_gap = int(round(cell_width * gap_ratio))
    step = max(2, cell_width // 8)
    positions = list(range(0, width - cell_width + 1, step))
    if not positions or positions[-1] != width - cell_width:
        positions.append(width - cell_width)

    options_by_position: list[tuple[_CellOption, ...]] = []
    for x in positions:
        cell = (x, top, cell_width, band_height)
        options = _cell_options(integral, squared, cell)
        options_by_position.append(
            tuple(
                _CellOption(option.digit, option.log_evidence - position_penalty)
                for option in options
            )
        )

    max_digits = min(config.max_digits, max(1, width // max(1, cell_width)))
    max_spacing = int(round(cell_width * 0.60))
    spacing_sigma = max(float(step), cell_width * 0.15)
    states: list[dict[int, list[_Path]]] = [dict() for _ in positions]
    for end_index, x in enumerate(positions):
        current_paths: dict[int, list[_Path]] = {}
        for option in options_by_position[end_index]:
            path = _Path(
                option.digit,
                (x,),
                (option.log_evidence,),
                option.log_evidence,
            )
            current_paths.setdefault(1, []).append(path)

        for previous_index in range(end_index):
            previous_x = positions[previous_index]
            gap = x - previous_x - cell_width
            if gap < 0 or gap > max_spacing:
                continue
            spacing_score = -0.5 * ((gap - target_gap) / spacing_sigma) ** 2
            for count, paths in states[previous_index].items():
                if count >= max_digits:
                    continue
                for path in paths:
                    for option in options_by_position[end_index]:
                        extended = _Path(
                            path.reading + option.digit,
                            path.positions + (x,),
                            path.cell_log_evidence + (option.log_evidence,),
                            path.log_evidence + option.log_evidence + spacing_score,
                        )
                        current_paths.setdefault(count + 1, []).append(extended)

        states[end_index] = {
            count: _retain_paths(paths)
            for count, paths in current_paths.items()
        }

    hypotheses = []
    for end_index, count_states in enumerate(states):
        for paths in count_states.values():
            for path in paths:
                hypotheses.append(
                    SequenceHypothesis(
                        path.reading,
                        0.0,
                        tuple((x, x + cell_width) for x in path.positions),
                        path.cell_log_evidence,
                        band,
                        cell_width,
                        target_gap,
                        0.0,
                        0.0,
                        1.0,
                        1.0,
                        0.0,
                    )
                )
    return hypotheses


def decode_grayscale(
    grayscale: np.ndarray,
    config: JointDecoderConfig = JointDecoderConfig(),
) -> JointDecodeResult:
    """Jointly select grayscale digit cells, boundaries, and a digit sequence.

    Candidate paths are proposed with the existing segment evidence and
    geometry search. Final ranking reconstructs the complete foreground band
    from each sequence's seven-segment templates. Its normalized score
    combines foreground recall, template precision, per-cell support, and
    interdigit-spacing consistency; competing complete sequences inside the
    configured score margin are rejected.
    """
    if (
        not isinstance(grayscale, np.ndarray)
        or grayscale.ndim != 2
        or 0 in grayscale.shape
        or not np.issubdtype(grayscale.dtype, np.number)
        or not np.all(np.isfinite(grayscale))
    ):
        raise ValueError("Grayscale display input must be a non-empty 2D numeric image.")
    if not 0 <= config.minimum_score_margin < 1:
        raise ValueError("Minimum normalized score margin must be in [0, 1).")
    gray = np.clip(grayscale, 0, 255).astype(np.float64)
    bands = _candidate_bands(gray, config)
    if not bands:
        return JointDecodeResult(None, False, ())

    integral, squared = _integral_images(gray)
    hypotheses: list[SequenceHypothesis] = []
    for band in bands:
        band_height = band[1] - band[0]
        for width_ratio in config.cell_width_height_ratios:
            cell_width = int(round(band_height * width_ratio))
            if cell_width < 8:
                continue
            position_count = max(1, int(np.ceil((gray.shape[1] - cell_width) / max(2, cell_width // 8))) + 1)
            position_penalty = log(position_count)
            for gap_ratio in config.interdigit_gap_width_ratios:
                hypotheses.extend(
                    _decode_geometry(
                        gray,
                        integral,
                        squared,
                        band,
                        cell_width,
                        gap_ratio,
                        position_penalty,
                        config,
                    )
                )

    evidence_by_geometry: dict[
        tuple[tuple[int, int], int],
        _ReconstructionEvidence,
    ] = {}
    rescored_hypotheses = []
    for hypothesis in hypotheses:
        geometry_key = (hypothesis.band, hypothesis.cell_width)
        evidence = evidence_by_geometry.get(geometry_key)
        if evidence is None:
            evidence = _foreground_evidence(
                gray,
                hypothesis.band,
                hypothesis.cell_width,
            )
            evidence_by_geometry[geometry_key] = evidence
        score = _score_reconstruction(hypothesis, evidence)
        rescored_hypotheses.append(
            SequenceHypothesis(
                hypothesis.reading,
                score.normalized_score,
                hypothesis.digit_bounds,
                hypothesis.cell_log_evidence,
                hypothesis.band,
                hypothesis.cell_width,
                hypothesis.target_gap,
                score.foreground_recall,
                score.foreground_precision,
                score.unexplained_foreground_fraction,
                score.unsupported_cell_fraction,
                score.spacing_consistency,
            )
        )

    best_by_reading: dict[str, SequenceHypothesis] = {}
    for hypothesis in rescored_hypotheses:
        previous = best_by_reading.get(hypothesis.reading)
        if previous is None or hypothesis.normalized_score > previous.normalized_score:
            best_by_reading[hypothesis.reading] = hypothesis
    ranked = sorted(
        best_by_reading.values(),
        key=lambda hypothesis: hypothesis.normalized_score,
        reverse=True,
    )[:config.max_alternatives]
    if not ranked:
        return JointDecodeResult(None, False, ())

    best = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    ambiguous = (
        best.normalized_score <= 0
        or (
            runner_up is not None
            and best.normalized_score - runner_up.normalized_score
            < config.minimum_score_margin
        )
    )
    return JointDecodeResult(
        None if ambiguous else best.reading,
        ambiguous,
        tuple(ranked),
    )
