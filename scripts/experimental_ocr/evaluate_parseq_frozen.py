"""Evaluate pretrained PARSeq on the frozen FieldLens OCR benchmark.

Execution modes:
    Default:
        Run the original frozen-benchmark evaluation.

    --compare-normalized:
        Compare original YOLO crops with content-aware normalized crops.

    --confidence-gate:
        Evaluate strict numeric-only candidate selection using existing A/B
        results. A decimal comma is canonicalized only when both crop variants
        independently produce the same single-comma numeric string.

Output contract:
    - ASCII digits 0-9
    - Optional single decimal point
    - Preserve leading zeros and decimal placement
    - Reject all other characters
    - Abstain when neither candidate can be accepted

The benchmark, source images, labels, original crops, historical predictions,
and model weights are read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2


# ---------------------------------------------------------------------------
# Project and PARSeq paths. Configure sys.path before importing FieldLens.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
PARSEQ_ROOT = ROOT.parent / "PARSeq"

if not (PARSEQ_ROOT / "strhub").is_dir():
    raise ModuleNotFoundError(f"PARSeq repository not found: {PARSEQ_ROOT}")

for search_path in (str(ROOT), str(PARSEQ_ROOT)):
    if search_path not in sys.path:
        sys.path.insert(0, search_path)

from src.fieldlens.recognition.parseq import ParseqRecognizer
from scripts.experimental_ocr.prepare_parseq_failure_crops import (
    crop_with_padding,
    normalize_crop,
)


# ---------------------------------------------------------------------------
# Benchmark and experiment paths
# ---------------------------------------------------------------------------
RUN_DIR = ROOT / "results" / "parseq_zero_shot" / "extended_162_run02"
BENCHMARK_DIR = RUN_DIR / "frozen_benchmark"
MANIFEST = BENCHMARK_DIR / "benchmark_manifest.csv"

# Historical baseline. Never overwrite this directory.
OUTPUT_DIR = RUN_DIR / "parseq_zero_shot_run01"
TEMP_OUTPUT_DIR = RUN_DIR / ".parseq_zero_shot_run01.tmp"
PREDICTIONS = "parseq_predictions.csv"
REPORT = "parseq_report.md"
HISTORICAL_PREDICTIONS = OUTPUT_DIR / PREDICTIONS

# Original-vs-normalized A/B experiment.
AB_OUTPUT_DIR = RUN_DIR / "parseq_normalization_ab_run01"
AB_TEMP_OUTPUT_DIR = RUN_DIR / ".parseq_normalization_ab_run01.tmp"
AB_PREDICTIONS = "normalization_ab_predictions.csv"
AB_REPORT = "normalization_ab_report.md"

# Strict output-policy experiment. Run 01/02 remain untouched.
GATE_OUTPUT_DIR = RUN_DIR / "parseq_confidence_gate_run03"
GATE_TEMP_OUTPUT_DIR = RUN_DIR / ".parseq_confidence_gate_run03.tmp"
GATE_PREDICTIONS = "confidence_gate_predictions.csv"
GATE_REPORT = "confidence_gate_report.md"


# ---------------------------------------------------------------------------
# Reading grammar
# ---------------------------------------------------------------------------
# Valid examples: 0, 001, 00.4, 1.03
# Invalid examples: -001, +001, 00:, 01,9, 007V, 1.2.3
READING_PATTERN = re.compile(r"^[0-9]{1,4}(?:\.[0-9]{1,3})?$", re.ASCII)
DECIMAL_COMMA_PATTERN = re.compile(r"^[0-9]{1,4},[0-9]{1,3}$", re.ASCII)
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def is_valid_reading(value: str) -> bool:
    """Accept only ASCII digits and an optional single decimal point."""
    return bool(READING_PATTERN.fullmatch(value or ""))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv_exclusive(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator: int, denominator: int) -> str:
    return "N/A" if denominator == 0 else f"{numerator / denominator:.2%}"


def normalized_image_hash(image) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode normalized crop.")
    return hashlib.sha256(encoded.tobytes()).hexdigest()


def mean_token_confidence(values: list[float]) -> float:
    if not values:
        raise ValueError("PARSeq returned no token confidences.")
    return sum(float(value) for value in values) / len(values)


def validate_benchmark(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Validate all 157 manifest rows and return 152 unique scoring rows."""
    expected_fields = {
        "image", "source_path", "source_sha256", "display_visible",
        "true_reading", "detection_status", "display_confidence",
        "crop_name", "evaluation_status", "duplicate_of",
    }
    if len(rows) != 157:
        raise ValueError(f"Expected 157 manifest rows; found {len(rows)}")
    if not rows:
        raise ValueError("Benchmark manifest is empty.")

    missing_fields = expected_fields - set(rows[0])
    if missing_fields:
        raise ValueError(f"Missing manifest columns: {sorted(missing_fields)}")

    names = [row["image"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate filenames found in frozen manifest.")

    included = [r for r in rows if r["evaluation_status"] == "INCLUDED"]
    duplicates = [r for r in rows if r["evaluation_status"] == "DUPLICATE"]
    statuses = {r["evaluation_status"] for r in rows} - {"INCLUDED", "DUPLICATE"}
    if statuses:
        raise ValueError(f"Unexpected evaluation statuses: {statuses}")
    if len(included) != 152 or len(duplicates) != 5:
        raise ValueError(
            f"Expected 152 included and 5 duplicates; found "
            f"{len(included)} and {len(duplicates)}"
        )

    included_by_name = {r["image"]: r for r in included}
    hashes = [r["source_sha256"].lower() for r in included]
    if len(set(hashes)) != 152:
        raise ValueError("Included rows do not contain 152 unique source hashes.")

    # Verify source files and SHA-256 hashes for all rows, including duplicates.
    for row in rows:
        name = row["image"]
        expected_hash = row["source_sha256"]
        if not SHA256_PATTERN.fullmatch(expected_hash or ""):
            raise ValueError(f"Invalid SHA-256 field for {name}")
        source = Path(row["source_path"])
        if not source.is_file():
            raise FileNotFoundError(f"Source image missing for {name}: {source}")
        if sha256_file(source).lower() != expected_hash.lower():
            raise ValueError(f"Source SHA-256 mismatch for {name}")

    # Verify duplicate-to-representative relationships.
    for row in duplicates:
        representative = included_by_name.get(row["duplicate_of"])
        if representative is None:
            raise ValueError(
                f"Invalid duplicate representative for {row['image']}: "
                f"{row['duplicate_of']!r}"
            )
        if row["source_sha256"].lower() != representative["source_sha256"].lower():
            raise ValueError(f"Duplicate hash mismatch for {row['image']}")
        if row["display_visible"] != representative["display_visible"]:
            raise ValueError(f"Duplicate visibility mismatch for {row['image']}")
        if row["true_reading"] != representative["true_reading"]:
            raise ValueError(f"Duplicate reading mismatch for {row['image']}")

    visibility_counts = Counter(r["display_visible"] for r in included)
    if visibility_counts != {"YES": 143, "NO": 9}:
        raise ValueError(f"Unexpected visibility counts: {visibility_counts}")

    detection_counts = Counter(r["detection_status"] for r in included)
    if detection_counts != {"DETECTED": 145, "DETECTION_FAILED": 7}:
        raise ValueError(f"Unexpected detection counts: {detection_counts}")

    for row in included:
        name = row["image"]
        visibility = row["display_visible"]
        detection = row["detection_status"]
        truth = row["true_reading"]

        if visibility == "YES":
            if not is_valid_reading(truth):
                raise ValueError(f"Invalid YES ground truth for {name}: {truth!r}")
        elif visibility == "NO":
            if truth:
                raise ValueError(f"NO image has a reading for {name}: {truth!r}")
        else:
            raise ValueError(f"Unexpected visibility label for {name}: {visibility!r}")

        if detection not in {"DETECTED", "DETECTION_FAILED"}:
            raise ValueError(f"Unexpected detection status for {name}: {detection!r}")

        if detection == "DETECTED":
            crop_name = row["crop_name"]
            if not crop_name or Path(crop_name).name != crop_name:
                raise ValueError(f"Invalid crop filename for {name}: {crop_name!r}")
            crop_path = RUN_DIR / crop_name
            if not crop_path.is_file():
                raise FileNotFoundError(f"Detected crop missing for {name}: {crop_path}")
        elif row["crop_name"]:
            raise ValueError(f"Detection failure unexpectedly has a crop for {name}")

    # Recompute detector confusion matrix rather than trusting report prose.
    tp = sum(r["display_visible"] == "YES" and r["detection_status"] == "DETECTED" for r in included)
    fp = sum(r["display_visible"] == "NO" and r["detection_status"] == "DETECTED" for r in included)
    tn = sum(r["display_visible"] == "NO" and r["detection_status"] == "DETECTION_FAILED" for r in included)
    fn = sum(r["display_visible"] == "YES" and r["detection_status"] == "DETECTION_FAILED" for r in included)
    if (tp, fp, tn, fn) != (143, 2, 7, 0):
        raise ValueError(f"Unexpected detector confusion matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

    return included


def load_historical_baseline(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Load and validate historical predictions against this exact cohort."""
    if not HISTORICAL_PREDICTIONS.is_file():
        raise FileNotFoundError(f"Historical baseline not found: {HISTORICAL_PREDICTIONS}")

    historical_rows = read_csv(HISTORICAL_PREDICTIONS)
    historical = {row["image"]: row for row in historical_rows}
    expected_names = {row["image"] for row in rows}

    if len(historical) != 152 or set(historical) != expected_names:
        raise ValueError("Historical baseline and frozen benchmark do not contain the same 152 images.")

    for row in rows:
        old = historical[row["image"]]
        for field in ("source_sha256",):
            if old[field].lower() != row[field].lower():
                raise ValueError(f"Historical {field} mismatch: {row['image']}")
        for field in ("display_visible", "true_reading", "detection_status", "crop_name"):
            if old[field] != row[field]:
                raise ValueError(f"Historical {field} mismatch: {row['image']}")
        if row["detection_status"] == "DETECTED" and "raw_prediction" not in old:
            raise ValueError(f"Historical prediction missing: {row['image']}")

    print("Historical baseline integrity checks: PASSED", flush=True)
    return historical


# ---------------------------------------------------------------------------
# Original evaluation mode (kept for reproducibility; LMDB import is lazy).
# ---------------------------------------------------------------------------
def run_original_evaluation(
    manifest_rows: list[dict[str, str]],
    rows: list[dict[str, str]],
) -> None:
    if OUTPUT_DIR.exists() or TEMP_OUTPUT_DIR.exists():
        raise FileExistsError(f"Original evaluation output already exists: {OUTPUT_DIR}")

    import torch
    from PIL import Image
    from strhub.data.module import SceneTextDataModule
    from strhub.models.utils import load_from_checkpoint

    print("Loading pretrained PARSeq model on CPU...", flush=True)
    model = load_from_checkpoint("pretrained=parseq").eval().to("cpu")
    transform = SceneTextDataModule.get_transform(model.hparams.img_size)
    print("Model loaded. Input size:", model.hparams.img_size, flush=True)

    results: list[dict[str, str]] = []
    inference_times: list[float] = []

    for index, row in enumerate(rows, start=1):
        name = row["image"]
        truth = row["true_reading"]
        visible = row["display_visible"] == "YES"

        if row["detection_status"] == "DETECTION_FAILED":
            results.append({
                "image": name,
                "source_sha256": row["source_sha256"],
                "display_visible": row["display_visible"],
                "true_reading": truth,
                "detection_status": row["detection_status"],
                "detector_result": "FN" if visible else "TN",
                "display_confidence": row["display_confidence"],
                "crop_name": "",
                "raw_prediction": "",
                "prediction_valid_format": "NOT_RUN",
                "ocr_scored": "YES" if visible else "NO",
                "exact_match": "NO" if visible else "",
                "inference_seconds": "",
            })
            print(f"[{index:03d}/152] {name}: detection failed", flush=True)
            continue

        crop_path = RUN_DIR / row["crop_name"]
        with Image.open(crop_path) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0)

        start = time.perf_counter()
        with torch.inference_mode():
            probabilities = model(tensor).softmax(-1)
            predictions, _ = model.tokenizer.decode(probabilities)
        elapsed = time.perf_counter() - start

        prediction = str(predictions[0])
        matched = prediction == truth if visible else False
        inference_times.append(elapsed)

        results.append({
            "image": name,
            "source_sha256": row["source_sha256"],
            "display_visible": row["display_visible"],
            "true_reading": truth,
            "detection_status": row["detection_status"],
            "detector_result": "TP" if visible else "FP",
            "display_confidence": row["display_confidence"],
            "crop_name": row["crop_name"],
            "raw_prediction": prediction,
            "prediction_valid_format": "YES" if is_valid_reading(prediction) else "NO",
            "ocr_scored": "YES" if visible else "NO",
            "exact_match": ("YES" if matched else "NO") if visible else "",
            "inference_seconds": f"{elapsed:.4f}",
        })
        print(
            f"[{index:03d}/152] {name}: truth={truth!r}, prediction={prediction!r}, "
            f"exact={('YES' if matched else 'NO') if visible else 'NOT SCORED'}",
            flush=True,
        )

    tp = sum(r["detector_result"] == "TP" for r in results)
    fp = sum(r["detector_result"] == "FP" for r in results)
    tn = sum(r["detector_result"] == "TN" for r in results)
    fn = sum(r["detector_result"] == "FN" for r in results)
    visible_rows = [r for r in results if r["display_visible"] == "YES"]
    visible_detected = [r for r in visible_rows if r["detection_status"] == "DETECTED"]
    exact = sum(r["exact_match"] == "YES" for r in visible_rows)
    valid_visible = sum(r["prediction_valid_format"] == "YES" for r in visible_detected)
    avg_time = sum(inference_times) / len(inference_times) if inference_times else 0.0

    report = f"""# PARSeq Zero-Shot FieldLens Evaluation

## Configuration
- Checkpoint: pretrained=parseq
- Device: CPU
- Input: original YOLO display crops
- Transform: PARSeq SceneTextDataModule.get_transform
- Character correction: none
- Scoring: exact raw string equality

## Cohort
- Frozen manifest rows: {len(manifest_rows)}
- Unique evaluation images: {len(results)}
- Duplicate rows excluded: 5
- Visible displays: {len(visible_rows)}
- Detected crops evaluated: {len(inference_times)}

## Detection
| Metric | Count |
|---|---:|
| TP | {tp} |
| FP | {fp} |
| TN | {tn} |
| FN | {fn} |

## OCR
| Metric | Result |
|---|---:|
| Valid-format predictions on detected visible crops | {valid_visible}/{len(visible_detected)} |
| Exact readings | {exact}/{len(visible_rows)} |
| End-to-end exact accuracy | {pct(exact, len(visible_rows))} |
| Recognition-only exact accuracy | {pct(exact, len(visible_detected))} |

Average model inference time: {avg_time:.4f}s per detected crop.

Raw decoder strings are preserved. Leading zeros and decimal placement must match exactly.
The benchmark is scored against manual labels and is not independently verified real-world accuracy.
"""

    TEMP_OUTPUT_DIR.mkdir(parents=False, exist_ok=False)
    try:
        write_csv_exclusive(TEMP_OUTPUT_DIR / PREDICTIONS, results)
        (TEMP_OUTPUT_DIR / REPORT).write_text(report, encoding="utf-8")
        TEMP_OUTPUT_DIR.rename(OUTPUT_DIR)
    except Exception:
        shutil.rmtree(TEMP_OUTPUT_DIR, ignore_errors=True)
        raise

    print("\n========== ORIGINAL PARSEQ SUMMARY ==========")
    print(f"Detector: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"Exact readings: {exact}/{len(visible_rows)} ({pct(exact, len(visible_rows))})")
    print(f"Recognition-only accuracy: {pct(exact, len(visible_detected))}")
    print(f"Average inference time: {avg_time:.4f}s")
    print(f"Output: {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Original vs normalized crop comparison.
# ---------------------------------------------------------------------------
def run_normalization_ab(rows: list[dict[str, str]]) -> None:
    if AB_OUTPUT_DIR.exists() or AB_TEMP_OUTPUT_DIR.exists():
        raise FileExistsError(f"A/B experiment output already exists: {AB_OUTPUT_DIR}")

    historical = load_historical_baseline(rows)
    recognizer = ParseqRecognizer(device="cpu")
    model_height, model_width = map(int, recognizer.model.hparams.img_size)

    if (model_width, model_height) != (128, 32):
        raise ValueError(
            f"This crop normalizer produces 128x32, but PARSeq expects "
            f"{model_width}x{model_height}. Update the normalizer before evaluating."
        )

    print(f"Starting paired A/B inference on {len(rows)} images; input={model_width}x{model_height}.", flush=True)

    results: list[dict[str, str]] = []
    normalized_images: dict[str, object] = {}
    original_times: list[float] = []
    normalized_times: list[float] = []

    for index, row in enumerate(rows, start=1):
        name = row["image"]
        truth = row["true_reading"]
        visible = row["display_visible"] == "YES"
        detected = row["detection_status"] == "DETECTED"
        old = historical[name]

        result = {
            "image": name,
            "source_sha256": row["source_sha256"],
            "display_visible": row["display_visible"],
            "true_reading": truth,
            "detection_status": row["detection_status"],
            "crop_name": row["crop_name"],
            "historical_prediction": old.get("raw_prediction", ""),
            "original_prediction": "",
            "normalized_prediction": "",
            "original_valid_format": "NOT_RUN",
            "normalized_valid_format": "NOT_RUN",
            "original_exact_match": "NO" if visible else "",
            "normalized_exact_match": "NO" if visible else "",
            "original_matches_historical": "NOT_RUN",
            "normalized_crop_sha256": "",
            "crop_x1": "",
            "crop_y1": "",
            "crop_x2": "",
            "crop_y2": "",
            "original_seconds": "",
            "normalized_seconds": "",
        }

        if not detected:
            results.append(result)
            print(f"[{index:03d}/152] {name}: detection failed", flush=True)
            continue

        crop_path = RUN_DIR / row["crop_name"]
        original = cv2.imread(str(crop_path))
        if original is None:
            raise ValueError(f"Could not decode crop: {crop_path}")

        start = time.perf_counter()
        original_prediction, _ = recognizer.predict(original)
        original_elapsed = time.perf_counter() - start

        start = time.perf_counter()
        tight, bbox, _, _ = crop_with_padding(original)
        normalized = normalize_crop(tight)
        if normalized.shape[:2] != (model_height, model_width):
            raise ValueError(f"Wrong normalized shape for {name}: {normalized.shape}")
        normalized_prediction, _ = recognizer.predict(normalized)
        normalized_elapsed = time.perf_counter() - start

        original_times.append(original_elapsed)
        normalized_times.append(normalized_elapsed)
        normalized_images[row["crop_name"]] = normalized

        original_exact = original_prediction == truth if visible else False
        normalized_exact = normalized_prediction == truth if visible else False
        original_parity = original_prediction == old["raw_prediction"]

        result.update({
            "original_prediction": original_prediction,
            "normalized_prediction": normalized_prediction,
            "original_valid_format": "YES" if is_valid_reading(original_prediction) else "NO",
            "normalized_valid_format": "YES" if is_valid_reading(normalized_prediction) else "NO",
            "original_exact_match": ("YES" if original_exact else "NO") if visible else "",
            "normalized_exact_match": ("YES" if normalized_exact else "NO") if visible else "",
            "original_matches_historical": "YES" if original_parity else "NO",
            "normalized_crop_sha256": normalized_image_hash(normalized),
            "crop_x1": str(bbox[0]),
            "crop_y1": str(bbox[1]),
            "crop_x2": str(bbox[2]),
            "crop_y2": str(bbox[3]),
            "original_seconds": f"{original_elapsed:.4f}",
            "normalized_seconds": f"{normalized_elapsed:.4f}",
        })
        results.append(result)

        print(
            f"[{index:03d}/152] {name}: truth={truth!r}, "
            f"A={original_prediction!r}, B={normalized_prediction!r}, "
            f"historical_parity={'YES' if original_parity else 'NO'}",
            flush=True,
        )
        del original, tight, normalized

    visible_rows = [r for r in results if r["display_visible"] == "YES"]
    original_correct = sum(r["original_exact_match"] == "YES" for r in visible_rows)
    normalized_correct = sum(r["normalized_exact_match"] == "YES" for r in visible_rows)
    improved = sum(
        r["original_exact_match"] == "NO" and r["normalized_exact_match"] == "YES"
        for r in visible_rows
    )
    regressed = sum(
        r["original_exact_match"] == "YES" and r["normalized_exact_match"] == "NO"
        for r in visible_rows
    )
    parity_rows = [r for r in results if r["original_matches_historical"] != "NOT_RUN"]
    parity_matches = sum(r["original_matches_historical"] == "YES" for r in parity_rows)
    avg_original = sum(original_times) / len(original_times) if original_times else 0.0
    avg_normalized = sum(normalized_times) / len(normalized_times) if normalized_times else 0.0

    report = f"""# PARSeq Frozen Benchmark: Normalization A/B

## Configuration
- Unique evaluation images: {len(results)}
- Visible displays: {len(visible_rows)}
- Detected crops evaluated: {len(original_times)}
- Checkpoint: pretrained=parseq; device: CPU
- A: Original YOLO crop
- B: Content-aware crop plus aspect-preserving 128x32 normalization
- Same ParseqRecognizer, model checkpoint, production transform and decoder
- No character correction or post-processing
- Scoring: exact raw string equality

## Results
| Metric | Original A | Normalized B |
|---|---:|---:|
| Exact readings | {original_correct}/{len(visible_rows)} | {normalized_correct}/{len(visible_rows)} |
| Accuracy | {pct(original_correct, len(visible_rows))} | {pct(normalized_correct, len(visible_rows))} |

## Paired changes
| Metric | Count |
|---|---:|
| Improved | {improved} |
| Regressed | {regressed} |
| Net change | {normalized_correct - original_correct:+d} |
| Historical prediction parity | {parity_matches}/{len(parity_rows)} |

## Timing
- Original average: {avg_original:.4f}s/crop
- Normalized average: {avg_normalized:.4f}s/crop (includes crop generation)

Historical parity must hold before attributing changes to normalization.
This is a development cohort, not an independent generalization estimate.
Original benchmark files, labels, source images, historical predictions and weights were not modified.
"""

    AB_TEMP_OUTPUT_DIR.mkdir(parents=False, exist_ok=False)
    try:
        crop_dir = AB_TEMP_OUTPUT_DIR / "normalized_crops"
        crop_dir.mkdir()
        for name, image in normalized_images.items():
            if not cv2.imwrite(str(crop_dir / name), image):
                raise RuntimeError(f"Could not save normalized crop: {name}")
        write_csv_exclusive(AB_TEMP_OUTPUT_DIR / AB_PREDICTIONS, results)
        (AB_TEMP_OUTPUT_DIR / AB_REPORT).write_text(report, encoding="utf-8")
        AB_TEMP_OUTPUT_DIR.rename(AB_OUTPUT_DIR)
    except Exception:
        shutil.rmtree(AB_TEMP_OUTPUT_DIR, ignore_errors=True)
        raise

    print("\n========== NORMALIZATION A/B SUMMARY ==========")
    print(f"Original exact: {original_correct}/143 ({pct(original_correct, 143)})")
    print(f"Normalized exact: {normalized_correct}/143 ({pct(normalized_correct, 143)})")
    print(f"Improved: {improved}; regressed: {regressed}; net: {normalized_correct - original_correct:+d}")
    print(f"Historical prediction parity: {parity_matches}/{len(parity_rows)}")
    print(f"Output: {AB_OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Validate existing A/B results before confidence-gate evaluation.
# ---------------------------------------------------------------------------
def validate_ab_results(
    benchmark_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    path = AB_OUTPUT_DIR / AB_PREDICTIONS
    if not path.is_file():
        raise FileNotFoundError(f"Run --compare-normalized first: {path}")

    rows = read_csv(path)
    if len(rows) != 152:
        raise ValueError(f"Expected 152 A/B rows; found {len(rows)}")

    by_image = {r["image"]: r for r in rows}
    expected = {r["image"]: r for r in benchmark_rows}
    if len(by_image) != 152 or set(by_image) != set(expected):
        raise ValueError("A/B results do not match the frozen benchmark image set.")

    detected = 0
    for name, result in by_image.items():
        benchmark = expected[name]
        if result["source_sha256"].lower() != benchmark["source_sha256"].lower():
            raise ValueError(f"A/B source hash mismatch: {name}")
        for field in ("true_reading", "display_visible", "detection_status", "crop_name"):
            if result[field] != benchmark[field]:
                raise ValueError(f"A/B {field} mismatch: {name}")

        if result["detection_status"] != "DETECTED":
            continue

        detected += 1
        if result["original_matches_historical"] != "YES":
            raise ValueError(
                f"Original prediction did not reproduce historical baseline: {name}"
            )

        original = result["original_prediction"]
        normalized = result["normalized_prediction"]
        if not original or not normalized:
            raise ValueError(f"Missing A/B prediction: {name}")

        if result["original_valid_format"] != ("YES" if is_valid_reading(original) else "NO"):
            raise ValueError(f"Original format flag mismatch: {name}")
        if result["normalized_valid_format"] != ("YES" if is_valid_reading(normalized) else "NO"):
            raise ValueError(f"Normalized format flag mismatch: {name}")

        normalized_path = AB_OUTPUT_DIR / "normalized_crops" / result["crop_name"]
        if not normalized_path.is_file():
            raise FileNotFoundError(normalized_path)

        expected_normalized_hash = result.get("normalized_crop_sha256", "")
        if expected_normalized_hash:
            if normalized_image_hash(cv2.imread(str(normalized_path))) != expected_normalized_hash:
                raise ValueError(f"Normalized crop hash mismatch: {name}")

    if detected != 145:
        raise ValueError(f"Expected 145 detected crops; found {detected}")

    print("A/B integrity and historical parity checks: PASSED (145/145)", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Prediction selection policy.
# ---------------------------------------------------------------------------
def select_candidate(
    original_prediction: str,
    normalized_prediction: str,
    original_mean: float | None = None,
    normalized_mean: float | None = None,
) -> tuple[str, str, str]:
    """Select a reading using format validation and confidence only.

    Ground truth is deliberately not an input to the selection function.
    A comma is canonicalized only when the two variants agree exactly on a
    single-comma numeric string.
    """
    original_valid = is_valid_reading(original_prediction)
    normalized_valid = is_valid_reading(normalized_prediction)

    # Conservative decimal-comma rule: both independent variants must agree.
    if (
        original_prediction == normalized_prediction
        and DECIMAL_COMMA_PATTERN.fullmatch(original_prediction)
    ):
        canonical = original_prediction.replace(",", ".")
        if not is_valid_reading(canonical):
            raise ValueError(f"Decimal-comma canonicalization invalid: {canonical!r}")
        return canonical, "DECIMAL_COMMA_AGREEMENT", "BOTH_VARIANTS_AGREE"

    if original_prediction == normalized_prediction and original_valid:
        return original_prediction, "ORIGINAL", "SAME_VALID_PREDICTION"

    if not original_valid and not normalized_valid:
        return "", "ABSTAIN", "BOTH_INVALID"

    if normalized_valid and not original_valid:
        return normalized_prediction, "NORMALIZED", "NORMALIZED_ONLY_VALID"

    if original_valid and not normalized_valid:
        return original_prediction, "ORIGINAL", "ORIGINAL_ONLY_VALID"

    # Both are valid and different. Confidence scores are required.
    if original_mean is None or normalized_mean is None:
        raise ValueError("Confidence scores required for two different valid predictions.")

    if normalized_mean > original_mean:
        return normalized_prediction, "NORMALIZED", "HIGHER_NORMALIZED_CONFIDENCE"

    return original_prediction, "ORIGINAL", "HIGHER_OR_EQUAL_ORIGINAL_CONFIDENCE"


# ---------------------------------------------------------------------------
# Confidence-gate experiment with strict numeric-only output.
# ---------------------------------------------------------------------------
def run_confidence_gate(benchmark_rows: list[dict[str, str]]) -> None:
    if GATE_OUTPUT_DIR.exists() or GATE_TEMP_OUTPUT_DIR.exists():
        raise FileExistsError(f"Confidence-gate output already exists: {GATE_OUTPUT_DIR}")

    ab_rows = validate_ab_results(benchmark_rows)

    # Only pairs with two different, independently valid numeric predictions
    # require confidence re-inference. One-valid/one-invalid pairs are resolved
    # by the format rule; same comma strings use the explicit comma rule.
    confidence_rows = [
        row for row in ab_rows
        if row["detection_status"] == "DETECTED"
        and row["original_prediction"] != row["normalized_prediction"]
        and is_valid_reading(row["original_prediction"])
        and is_valid_reading(row["normalized_prediction"])
    ]

    print("\n========== STRICT CONFIDENCE GATE RUN 03 ==========")
    print(f"Pairs requiring confidence comparison: {len(confidence_rows)}", flush=True)

    confidence_by_image: dict[str, dict[str, float | int]] = {}
    if confidence_rows:
        recognizer = ParseqRecognizer(device="cpu")

        for index, row in enumerate(confidence_rows, start=1):
            name = row["image"]
            original_path = RUN_DIR / row["crop_name"]
            normalized_path = AB_OUTPUT_DIR / "normalized_crops" / row["crop_name"]

            original_image = cv2.imread(str(original_path))
            normalized_image = cv2.imread(str(normalized_path))
            if original_image is None:
                raise ValueError(f"Cannot read original crop: {original_path}")
            if normalized_image is None:
                raise ValueError(f"Cannot read normalized crop: {normalized_path}")

            start = time.perf_counter()
            original_result, original_conf = recognizer.predict(original_image)
            normalized_result, normalized_conf = recognizer.predict(normalized_image)
            elapsed = time.perf_counter() - start

            if original_result != row["original_prediction"]:
                raise ValueError(f"Original prediction changed during confidence inference: {name}")
            if normalized_result != row["normalized_prediction"]:
                raise ValueError(f"Normalized prediction changed during confidence inference: {name}")

            confidence_by_image[name] = {
                "original_mean": mean_token_confidence(original_conf),
                "normalized_mean": mean_token_confidence(normalized_conf),
                "original_count": len(original_conf),
                "normalized_count": len(normalized_conf),
                "seconds": elapsed,
            }

            print(f"[{index:03d}/{len(confidence_rows)}] {name}: confidence comparison complete", flush=True)
            del original_image, normalized_image

    results: list[dict[str, str]] = []

    for index, row in enumerate(ab_rows, start=1):
        name = row["image"]
        truth = row["true_reading"]
        visible = row["display_visible"] == "YES"
        detected = row["detection_status"] == "DETECTED"

        original_prediction = row["original_prediction"]
        normalized_prediction = row["normalized_prediction"]

        original_mean = None
        normalized_mean = None
        original_confidence_count: int | str = ""
        normalized_confidence_count: int | str = ""
        confidence_seconds = ""

        if not detected:
            gated_prediction = ""
            selected_variant = "NOT_EVALUATED"
            selection_reason = "NO_DISPLAY"
            output_status = "NO_DISPLAY"
        else:
            confidence = confidence_by_image.get(name)
            if confidence is not None:
                original_mean = float(confidence["original_mean"])
                normalized_mean = float(confidence["normalized_mean"])
                original_confidence_count = int(confidence["original_count"])
                normalized_confidence_count = int(confidence["normalized_count"])
                confidence_seconds = f"{float(confidence['seconds']):.4f}"

            gated_prediction, selected_variant, selection_reason = select_candidate(
                original_prediction,
                normalized_prediction,
                original_mean,
                normalized_mean,
            )

            if gated_prediction:
                if not is_valid_reading(gated_prediction):
                    raise ValueError(
                        f"Invalid OCR_RESULT escaped selection: {name}: {gated_prediction!r}"
                    )
                output_status = "OCR_RESULT"
            else:
                output_status = "INVALID_FORMAT"

        gated_exact = (
            gated_prediction == truth
            if visible and output_status == "OCR_RESULT"
            else False
        )

        result = dict(row)
        result.update({
            "original_mean_confidence": f"{original_mean:.6f}" if original_mean is not None else "",
            "normalized_mean_confidence": f"{normalized_mean:.6f}" if normalized_mean is not None else "",
            "original_confidence_count": str(original_confidence_count),
            "normalized_confidence_count": str(normalized_confidence_count),
            "confidence_inference_seconds": confidence_seconds,
            "selected_variant": selected_variant,
            "selection_reason": selection_reason,
            "gated_prediction": gated_prediction,
            "gated_valid_format": "YES" if output_status == "OCR_RESULT" else "NO" if output_status == "INVALID_FORMAT" else "NOT_RUN",
            "output_status": output_status,
            "gated_exact_match": ("YES" if gated_exact else "NO") if visible else "",
        })
        results.append(result)

        print(
            f"[{index:03d}/152] {name}: selected={selected_variant}, "
            f"status={output_status}, reading={gated_prediction!r}",
            flush=True,
        )

    # Enforce the output contract across every accepted OCR result.
    invalid_accepted = [
        row for row in results
        if row["output_status"] == "OCR_RESULT"
        and not is_valid_reading(row["gated_prediction"])
    ]
    if invalid_accepted:
        raise AssertionError(f"Invalid accepted outputs: {invalid_accepted[:3]}")

    visible_rows = [r for r in results if r["display_visible"] == "YES"]
    detected_rows = [r for r in results if r["detection_status"] == "DETECTED"]

    original_correct = sum(r["original_exact_match"] == "YES" for r in visible_rows)
    normalized_correct = sum(r["normalized_exact_match"] == "YES" for r in visible_rows)
    gated_correct = sum(r["gated_exact_match"] == "YES" for r in visible_rows)

    improved = sum(
        r["original_exact_match"] == "NO" and r["gated_exact_match"] == "YES"
        for r in visible_rows
    )
    regressed = sum(
        r["original_exact_match"] == "YES" and r["gated_exact_match"] == "NO"
        for r in visible_rows
    )

    normalized_selected = sum(r["selected_variant"] == "NORMALIZED" for r in detected_rows)
    original_selected = sum(r["selected_variant"] == "ORIGINAL" for r in detected_rows)
    decimal_comma_selected = sum(
        r["selected_variant"] == "DECIMAL_COMMA_AGREEMENT"
        for r in detected_rows
    )
    abstentions = sum(r["output_status"] == "INVALID_FORMAT" for r in detected_rows)
    valid_outputs = sum(r["output_status"] == "OCR_RESULT" for r in detected_rows)
    no_display = sum(r["output_status"] == "NO_DISPLAY" for r in results)

    confidence_comparisons = len(confidence_by_image)
    average_confidence_time = (
        sum(float(item["seconds"]) for item in confidence_by_image.values())
        / confidence_comparisons
        if confidence_comparisons else 0.0
    )

    report = f"""# PARSeq Strict Confidence Gate — Run 03

## Output contract
- Accepted: ASCII digits 0-9 and an optional single decimal point.
- Rejected: signs, commas, colons, quotes, letters, units, multiple decimal points, and other characters.
- Leading zeros and decimal placement are preserved.
- Invalid candidate pairs produce an explicit abstention.

## Selection policy
1. If both variants produce the same valid numeric string, retain it.
2. If both variants produce the same single-comma numeric string, convert that comma to a decimal point.
3. If only one candidate is valid, select that candidate.
4. If neither is valid, abstain.
5. If both are valid but differ, select the higher mean token-confidence candidate; ties retain original.
6. Ground truth is used only for scoring, never for selection.

## Exact-reading results
| Configuration | Exact readings | Accuracy |
|---|---:|---:|
| Original | {original_correct}/143 | {pct(original_correct, 143)} |
| Global normalization | {normalized_correct}/143 | {pct(normalized_correct, 143)} |
| Strict gate with paired decimal-comma recovery | {gated_correct}/143 | {pct(gated_correct, 143)} |

## Paired changes versus original
| Metric | Count |
|---|---:|
| Improved | {improved} |
| Regressed | {regressed} |
| Net change | {gated_correct - original_correct:+d} |

## Selection breakdown
| Selection | Count |
|---|---:|
| Original | {original_selected} |
| Normalized | {normalized_selected} |
| Decimal-comma canonicalizations | {decimal_comma_selected} |
| Invalid-format abstentions | {abstentions} |
| Valid numeric OCR outputs | {valid_outputs} |
| No-display cases | {no_display} |

## Confidence inference
- Differing valid candidate pairs re-evaluated: {confidence_comparisons}
- Average paired confidence inference: {average_confidence_time:.4f}s/image
- Mean token confidence is not calibrated and may vary with output length.

## Validation
- A/B source and crop metadata checked against the frozen manifest.
- Original A predictions required to match historical predictions on all detected crops.
- Every OCR_RESULT is asserted to match the numeric-only output grammar.
- Decimal-comma conversion is allowed only when both preprocessing variants agree exactly.
- This is a development benchmark, not an independent generalization estimate.
- Benchmark files, labels, original crops, historical predictions, and model weights were not modified.

## Files
- {GATE_PREDICTIONS}: per-image selected outputs and scoring
- {GATE_REPORT}: aggregate report
"""

    GATE_TEMP_OUTPUT_DIR.mkdir(parents=False, exist_ok=False)
    try:
        write_csv_exclusive(GATE_TEMP_OUTPUT_DIR / GATE_PREDICTIONS, results)
        (GATE_TEMP_OUTPUT_DIR / GATE_REPORT).write_text(report, encoding="utf-8")
        GATE_TEMP_OUTPUT_DIR.rename(GATE_OUTPUT_DIR)
    except Exception:
        shutil.rmtree(GATE_TEMP_OUTPUT_DIR, ignore_errors=True)
        raise

    print("\n========== STRICT CONFIDENCE GATE RUN 03 SUMMARY ==========")
    print(f"Original:   {original_correct}/143 ({pct(original_correct, 143)})")
    print(f"Normalized: {normalized_correct}/143 ({pct(normalized_correct, 143)})")
    print(f"Strict gate: {gated_correct}/143 ({pct(gated_correct, 143)})")
    print(f"Improved: {improved}; regressed: {regressed}; net: {gated_correct - original_correct:+d}")
    print(f"Original selected: {original_selected}")
    print(f"Normalized selected: {normalized_selected}")
    print(f"Decimal-comma canonicalizations: {decimal_comma_selected}")
    print(f"Abstentions: {abstentions}")
    print(f"Valid numeric outputs: {valid_outputs}")
    print(f"No-display cases: {no_display}")
    print(f"Confidence comparisons: {confidence_comparisons}")
    print(f"Average confidence inference: {average_confidence_time:.4f}s")
    print(f"Invalid OCR_RESULT outputs: {len(invalid_accepted)}")
    print(f"CSV: {GATE_OUTPUT_DIR / GATE_PREDICTIONS}")
    print(f"Report: {GATE_OUTPUT_DIR / GATE_REPORT}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained PARSeq on the frozen FieldLens benchmark."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--compare-normalized",
        action="store_true",
        help="Compare original YOLO crops against content-aware normalized crops.",
    )
    modes.add_argument(
        "--confidence-gate",
        action="store_true",
        help="Run strict confidence gating and paired decimal-comma recovery using saved A/B results.",
    )
    args = parser.parse_args()

    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    print("\nReading frozen benchmark...", flush=True)
    manifest_rows = read_csv(MANIFEST)
    rows = validate_benchmark(manifest_rows)
    print("Benchmark integrity checks: PASSED", flush=True)
    print("Unique evaluation images:", len(rows), flush=True)

    if args.confidence_gate:
        run_confidence_gate(rows)
    elif args.compare_normalized:
        run_normalization_ab(rows)
    else:
        run_original_evaluation(manifest_rows, rows)


if __name__ == "__main__":
    main()
