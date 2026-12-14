"""Compare the experimental classifier with production on a frozen image set."""

import argparse
import csv
import hashlib
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_fieldlens import (  # noqa: E402
    CLASS_NAMES,
    MODEL_PATH,
    decode_digit_regions,
    detect_decimal_point,
    insert_decimal_point,
    preprocess_display,
    segment_digits,
)
from src.fieldlens.recognition.classifier import classify_digit  # noqa: E402
from scripts.experimental_ocr.geometry_classifier import (  # noqa: E402
    classify_candidates,
    reconcile_boundary_decision,
)
from scripts.experimental_ocr.grayscale_classifier import (  # noqa: E402
    classify_candidate_with_grayscale,
    original_grayscale_display_roi,
)

EXPERIMENTAL_DIR = Path(__file__).resolve().parent
COMPARISON_PATH = ROOT / "results" / "benchmark_validation_2026-12-13" / "benchmark_comparison.csv"
IMAGE_DIR = ROOT / "dataset" / "images" / "val"
PRIMARY_COUNT = 40
CSV_FIELDS = (
    "image",
    "image_sha256",
    "manual_reading",
    "saved_baseline_prediction",
    "production_prediction",
    "experimental_prediction",
    "display_detected",
    "display_confidence",
    "candidate_count",
    "expected_digit_count",
    "saved_baseline_exact",
    "production_exact",
    "experimental_exact",
    "production_failure_stage",
    "experimental_failure_stage",
    "candidate_diagnostics",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_primary_rows() -> list[dict[str, str]]:
    with COMPARISON_PATH.open(newline="", encoding="utf-8-sig") as source:
        rows = [
            row for row in csv.DictReader(source)
            if row["primary_benchmark_eligible"] == "YES"
        ]
    names = [row["image"] for row in rows]
    if len(rows) != PRIMARY_COUNT or len(set(names)) != PRIMARY_COUNT:
        raise ValueError(
            f"Expected exactly {PRIMARY_COUNT} unique primary images; found {len(rows)}."
        )
    for row in rows:
        if not row["manual_true_reading"] or row["historical_prediction"] is None:
            raise ValueError(f"Missing frozen label or baseline for {row['image']}.")
        if not (IMAGE_DIR / row["image"]).is_file():
            raise FileNotFoundError(f"Benchmark image is missing: {IMAGE_DIR / row['image']}")
    return rows


def _classify_with_both(
    model: YOLO,
    row: dict[str, str],
    classifier_variant: str = "geometry",
) -> dict[str, Any]:
    if classifier_variant not in {"geometry", "grayscale"}:
        raise ValueError(f"Unknown classifier variant: {classifier_variant}")
    image_path = IMAGE_DIR / row["image"]
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not decode benchmark image: {image_path}")

    predictions = model.predict(source=image, conf=0.25, verbose=False)
    result = predictions[0]
    displays: list[tuple[float, int, int, int, int]] = []
    if result.boxes is not None:
        for box in result.boxes:
            if CLASS_NAMES.get(int(box.cls.item())) != "display":
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            displays.append((float(box.conf.item()), x1, y1, x2, y2))

    if not displays:
        return {
            "image_sha256": _sha256(image_path),
            "production_prediction": "",
            "experimental_prediction": "",
            "display_detected": False,
            "display_confidence": "",
            "candidate_count": 0,
            "candidate_diagnostics": "[]",
        }

    confidence, x1, y1, x2, y2 = max(displays, key=lambda item: item[0])
    image_height, image_width = image.shape[:2]
    crop = image[max(0, y1):min(image_height, y2), max(0, x1):min(image_width, x2)]
    if crop.size == 0:
        raise ValueError(f"Detector returned an empty display crop for {row['image']}.")

    _, binary = preprocess_display(crop)
    decimal_candidates = detect_decimal_point(binary)
    digits, roi, bounds, roi_y_offset = segment_digits(binary)

    with redirect_stdout(StringIO()):
        production_reading, production_bounds = decode_digit_regions(digits, bounds)
        if production_reading and "?" not in production_reading:
            production_reading = insert_decimal_point(
                production_reading,
                production_bounds,
                decimal_candidates,
                roi.shape[0],
                roi_y_offset,
            )

    masks = [(digit < 128).astype("uint8") * 255 for digit in digits]
    classifications = classify_candidates(masks)
    if classifier_variant == "grayscale":
        grayscale_roi = original_grayscale_display_roi(crop)
        grayscale_candidates = [
            grayscale_roi[
                roi_y_offset:roi_y_offset + roi.shape[0],
                start:end,
            ]
            for start, end in bounds
        ]
        if len(grayscale_candidates) != len(masks) or any(
            grayscale.shape != mask.shape
            for grayscale, mask in zip(grayscale_candidates, masks)
        ):
            raise RuntimeError(
                f"Grayscale candidates did not align with segmentation for {row['image']}."
            )
        classifications = [
            classify_candidate_with_grayscale(mask, grayscale, geometry)
            for mask, grayscale, geometry in zip(
                masks,
                grayscale_candidates,
                classifications,
            )
        ]
    production_digit_evidence = [classify_digit(digit) for digit in digits]
    candidate_edges = [
        x1 <= 0 or x2 >= roi.shape[1]
        for x1, x2 in bounds
    ]
    classifications = [
        reconcile_boundary_decision(classification, production[0], at_edge)
        for classification, production, at_edge in zip(
            classifications,
            production_digit_evidence,
            candidate_edges,
        )
    ]

    experimental_characters: list[str] = []
    experimental_bounds: list[tuple[int, int]] = []
    discarded_narrow_fragments: set[int] = set()
    for index, (classification, digit_image, bounds_pair) in enumerate(
        zip(classifications, digits, bounds)
    ):
        if classification.digit is None:
            digit_height, digit_width = digit_image.shape
            if digit_width / float(digit_height) < 0.35:
                discarded_narrow_fragments.add(index)
                continue
            experimental_characters.append("?")
        else:
            experimental_characters.append(classification.digit)
        experimental_bounds.append(bounds_pair)
    experimental_reading = "".join(experimental_characters)
    if experimental_reading and "?" not in experimental_reading:
        experimental_reading = insert_decimal_point(
            experimental_reading,
            experimental_bounds,
            decimal_candidates,
            roi.shape[0],
            roi_y_offset,
        )

    candidate_diagnostics = [
        {
            **asdict(classification),
            "bounds": list(bound),
            "touches_roi_boundary": touches_boundary,
            "production_digit": production_digit,
            "production_segment_occupancy": {
                name: round(score, 6)
                for name, score in production_scores.items()
            },
            "discarded_as_narrow_fragment": index in discarded_narrow_fragments,
        }
        for index, (classification, bound, touches_boundary, (production_digit, production_scores))
        in enumerate(zip(
            classifications,
            bounds,
            candidate_edges,
            production_digit_evidence,
        ))
    ]
    return {
        "image_sha256": _sha256(image_path),
        "production_prediction": production_reading,
        "experimental_prediction": experimental_reading,
        "display_detected": True,
        "display_confidence": f"{confidence:.6f}",
        "candidate_count": len(digits),
        "candidate_diagnostics": json.dumps(
            candidate_diagnostics,
            sort_keys=True,
            separators=(",", ":"),
        ),
    }


def _failure_stage(
    detected: bool,
    candidate_count: int,
    expected_digit_count: int,
    exact: bool,
) -> str:
    if not detected:
        return "DETECTION_FAILURE"
    if exact:
        return "CORRECT_READING"
    if candidate_count != expected_digit_count:
        return "SEGMENTATION_FAILURE_CANDIDATE_COUNT_MISMATCH"
    return "DIGIT_DECODING_FAILURE"


def _write_summary(
    path: Path,
    rows: list[dict[str, str]],
    classifier_variant: str = "geometry",
) -> None:
    baseline_exact = sum(row["saved_baseline_exact"] == "YES" for row in rows)
    production_exact = sum(row["production_exact"] == "YES" for row in rows)
    experimental_exact = sum(row["experimental_exact"] == "YES" for row in rows)
    improvements = [
        row["image"] for row in rows
        if row["saved_baseline_exact"] == "NO" and row["experimental_exact"] == "YES"
    ]
    regressions = [
        row["image"] for row in rows
        if row["saved_baseline_exact"] == "YES" and row["experimental_exact"] == "NO"
    ]
    production_regressions = [
        row["image"] for row in rows
        if row["production_exact"] == "YES" and row["experimental_exact"] == "NO"
    ]
    leading_zero_total = sum(row["manual_reading"].startswith("0") for row in rows)
    leading_zero_preserved = sum(
        row["manual_reading"].startswith("0")
        and row["experimental_prediction"].startswith("0")
        for row in rows
    )
    decimal_total = sum("." in row["manual_reading"] for row in rows)
    decimal_preserved = sum(
        "." in row["manual_reading"]
        and row["experimental_prediction"] == row["manual_reading"]
        for row in rows
    )
    failure_counts: dict[str, int] = {}
    for row in rows:
        stage = row["experimental_failure_stage"]
        failure_counts[stage] = failure_counts.get(stage, 0) + 1

    path.write_text(
        "\n".join(
            [
                f"# {classifier_variant.title()} classifier evaluation",
                "",
                "The frozen manual readings are provisional labels; this report does not treat them as independently verified ground truth.",
                "",
                f"- Primary images evaluated: {len(rows)}",
                f"- Saved baseline exact readings: {baseline_exact}/{len(rows)}",
                f"- Same-run production exact readings: {production_exact}/{len(rows)}",
                f"- Experimental exact readings: {experimental_exact}/{len(rows)}",
                f"- Experimental detection failures: {failure_counts.get('DETECTION_FAILURE', 0)}",
                f"- Experimental segmentation-count failures: {failure_counts.get('SEGMENTATION_FAILURE_CANDIDATE_COUNT_MISMATCH', 0)}",
                f"- Experimental decoding failures: {failure_counts.get('DIGIT_DECODING_FAILURE', 0)}",
                f"- Experimental correct readings: {failure_counts.get('CORRECT_READING', 0)}",
                f"- Leading-zero cases preserved: {leading_zero_preserved}/{leading_zero_total}",
                f"- Decimal readings exact: {decimal_preserved}/{decimal_total}",
                f"- Improvements over saved baseline: {', '.join(improvements) if improvements else 'none'}",
                f"- Regressions against saved baseline: {', '.join(regressions) if regressions else 'none'}",
                f"- Regressions against same-run production: {', '.join(production_regressions) if production_regressions else 'none'}",
                "",
                "All predictions use the same YOLO detections, display crops, preprocessing, segmentation, and decimal handling; only the digit classifier differs.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def evaluate(
    output_dir: Path,
    classifier_variant: str = "geometry",
) -> Path:
    """Run the frozen primary set and write a new, non-overwriting result directory."""
    if classifier_variant not in {"geometry", "grayscale"}:
        raise ValueError(f"Unknown classifier variant: {classifier_variant}")
    output_dir = output_dir.resolve()
    try:
        output_dir.relative_to(EXPERIMENTAL_DIR.resolve())
    except ValueError as error:
        raise ValueError("Output directory must be under scripts/experimental_ocr/.") from error
    if output_dir == EXPERIMENTAL_DIR.resolve() or output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO checkpoint is missing: {MODEL_PATH}")

    benchmark_rows = _load_primary_rows()
    model = YOLO(str(MODEL_PATH))
    output_rows: list[dict[str, str]] = []
    for row in benchmark_rows:
        result = _classify_with_both(model, row, classifier_variant)
        manual = row["manual_true_reading"]
        baseline_prediction = row["historical_prediction"]
        production = result["production_prediction"]
        experimental = result["experimental_prediction"]
        expected_digit_count = sum(character.isdigit() for character in manual)
        production_exact = production == manual
        experimental_exact = experimental == manual
        output_rows.append(
            {
                "image": row["image"],
                "image_sha256": result["image_sha256"],
                "manual_reading": manual,
                "saved_baseline_prediction": baseline_prediction,
                "production_prediction": production,
                "experimental_prediction": experimental,
                "display_detected": "YES" if result["display_detected"] else "NO",
                "display_confidence": result["display_confidence"],
                "candidate_count": str(result["candidate_count"]),
                "expected_digit_count": str(expected_digit_count),
                "saved_baseline_exact": (
                    "YES" if row["manual_vs_historical_prediction_agreement"] == "YES" else "NO"
                ),
                "production_exact": "YES" if production_exact else "NO",
                "experimental_exact": "YES" if experimental_exact else "NO",
                "production_failure_stage": _failure_stage(
                    result["display_detected"],
                    result["candidate_count"],
                    expected_digit_count,
                    production_exact,
                ),
                "experimental_failure_stage": _failure_stage(
                    result["display_detected"],
                    result["candidate_count"],
                    expected_digit_count,
                    experimental_exact,
                ),
                "candidate_diagnostics": result["candidate_diagnostics"],
            }
        )

    output_dir.mkdir(parents=True)
    with (output_dir / "per_image_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)
    _write_summary(
        output_dir / "evaluation_report.md",
        output_rows,
        classifier_variant,
    )
    (output_dir / "input_hashes.json").write_text(
        json.dumps(
            {
                "benchmark_comparison_sha256": _sha256(COMPARISON_PATH),
                "model_sha256": _sha256(MODEL_PATH),
                "primary_image_sha256": {
                    row["image"]: output["image_sha256"]
                    for row, output in zip(benchmark_rows, output_rows)
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New output directory under scripts/experimental_ocr/.",
    )
    parser.add_argument(
        "--classifier",
        choices=("geometry", "grayscale"),
        default="geometry",
        help="Experimental classifier variant to evaluate.",
    )
    args = parser.parse_args()
    print(evaluate(args.output_dir, args.classifier))


if __name__ == "__main__":
    main()
