"""Reproduce the v2 comparison without writing outside this experiment package."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experimental_ocr.pipeline import ImageRecognition, recognize_image


PACKAGE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "dataset" / "images" / "val"
MODEL_PATH = ROOT / "models" / "fieldlens" / "best.pt"
MANUAL_CSV = ROOT / "results" / "audit_2026-12-13" / "manual_ground_truth.csv"
MANIFEST_CSV = ROOT / "results" / "benchmark_validation_2026-12-13" / "benchmark_manifest.csv"
BASELINE_CSV = ROOT / "results" / "ocr_validation_predictions.csv"
CONFIDENCE = 0.25


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def parse_reading(value: str) -> tuple[str, int | None] | None:
    if re.fullmatch(r"\d{3}", value or ""):
        return value, None
    match = re.fullmatch(r"(\d{2})\.(\d)", value or "")
    if match:
        return match.group(1) + match.group(2), 2
    return None


def exact_reading(truth: str, prediction: str | None) -> bool:
    expected = parse_reading(truth)
    observed = parse_reading(prediction or "")
    return expected is not None and observed == expected


def decimal_status(row: dict[str, str]) -> str | None:
    encoded = row["v2_decimal_json"]
    return json.loads(encoded)["status"] if encoded else None


def failure_stage(status: str, region_count: int, truth: str, prediction: str | None) -> str:
    if status == "NO_DISPLAY":
        return "DETECTION_FAILURE"
    if exact_reading(truth, prediction):
        return "CORRECT_READING"
    expected_count = len(parse_reading(truth)[0])
    if region_count != expected_count:
        return "SEGMENTATION_FAILURE"
    return "DIGIT_DECODING_FAILURE"


def candidate_payload(result: ImageRecognition) -> list[dict[str, object]]:
    payload = []
    for item in result.candidates:
        candidate = item.candidate
        decoded = item.recognition
        payload.append({
            "index": candidate.index,
            "bbox_xyxy": list(candidate.bbox),
            "aspect_ratio": round(candidate.aspect_ratio, 4),
            "foreground_density": round(candidate.density, 4),
            "component_count": candidate.component_count,
            "quality": round(candidate.quality, 4),
            "split_by_valley": candidate.split_by_valley,
            "digit": decoded.digit or "?",
            "confidence": round(decoded.confidence, 4),
            "activation_pattern": decoded.activation_pattern,
            "segment_occupancy": decoded.segment_occupancy,
            "normalized_segment_strength": decoded.normalized_segment_strength,
            "best_template_cost": decoded.best_template_cost,
            "template_margin": decoded.template_margin,
            "rejection_reason": decoded.rejection_reason,
        })
    return payload


def row_for_result(
    image_name: str,
    truth: str,
    old: dict[str, str],
    result: ImageRecognition,
) -> dict[str, str]:
    v2_reading = result.final_reading
    old_match = exact_reading(truth, old["prediction"])
    new_match = exact_reading(truth, v2_reading)
    truth_digits = parse_reading(truth)[0]
    v2_digits = "".join(re.findall(r"\d", result.partial_reading))
    decimal = result.decimal
    bbox = json.dumps(result.display_bbox) if result.display_bbox else ""
    decimal_json = json.dumps({
        "status": decimal.status,
        "position": decimal.position,
        "confidence": round(decimal.confidence, 4),
        "reason": decimal.reason,
        "candidates": decimal.candidates,
    }, ensure_ascii=False) if decimal else ""
    segmentation = result.segmentation
    return {
        "image": image_name,
        "manual_reading": truth,
        "old_prediction": old["prediction"],
        "old_status": old["status"],
        "old_segmented_regions": old["digit_count"],
        "old_exact_match": "YES" if old_match else "NO",
        "v2_status": result.status,
        "v2_partial_reading": result.partial_reading,
        "v2_final_reading": v2_reading or "",
        "v2_exact_match": "YES" if new_match else "NO",
        "v2_failure_stage": failure_stage(
            result.status,
            len(result.candidates),
            truth,
            v2_reading,
        ),
        "v2_failure_reason": result.failure_reason,
        "v2_detection_confidence": (
            "" if result.detection_confidence is None
            else f"{result.detection_confidence:.5f}"
        ),
        "v2_display_bbox_xyxy": bbox,
        "v2_candidate_count": str(len(result.candidates)),
        "v2_candidates_json": json.dumps(candidate_payload(result), ensure_ascii=False),
        "v2_rejected_regions_json": json.dumps(
            segmentation.rejected_regions if segmentation else [],
            ensure_ascii=False,
        ),
        "v2_decimal_json": decimal_json,
        "v2_decimal_position": (
            "" if decimal is None or decimal.position is None
            else str(decimal.position)
        ),
        "leading_zero_expected": "YES" if truth_digits.startswith("0") else "NO",
        "leading_zero_preserved": (
            "YES" if truth_digits.startswith("0") and v2_digits.startswith("0") else "NO"
        ),
        "change_vs_old": (
            "IMPROVEMENT" if new_match and not old_match
            else "REGRESSION" if old_match and not new_match
            else "BOTH_CORRECT" if old_match and new_match
            else "BOTH_INCORRECT"
        ),
    }


def digit_diagnostic_rows(
    image_name: str,
    truth: str,
    result: ImageRecognition,
) -> list[dict[str, str]]:
    rows = []
    for item in result.candidates:
        candidate = item.candidate
        decoded = item.recognition
        rows.append({
            "image": image_name,
            "manual_reading_for_image_only": truth,
            "candidate_index": str(candidate.index),
            "bbox_xyxy_in_display_crop": json.dumps(candidate.bbox),
            "aspect_ratio": f"{candidate.aspect_ratio:.5f}",
            "foreground_density": f"{candidate.density:.5f}",
            "component_count": str(candidate.component_count),
            "candidate_quality": f"{candidate.quality:.5f}",
            "split_by_projection_valley": str(candidate.split_by_valley),
            "recognized_digit": decoded.digit or "?",
            "confidence": f"{decoded.confidence:.5f}",
            "activation_pattern": decoded.activation_pattern,
            "segment_occupancy_json": json.dumps(decoded.segment_occupancy),
            "normalized_segment_strength_json": json.dumps(decoded.normalized_segment_strength),
            "best_template_cost": f"{decoded.best_template_cost:.5f}",
            "template_margin": f"{decoded.template_margin:.5f}",
            "rejection_reason": decoded.rejection_reason,
        })
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_report(
    primary_rows: list[dict[str, str]],
    uncertain_rows: list[dict[str, str]],
    stage_counts: Counter,
    old_stage_counts: Counter,
    model_hash: str,
    manual_hash: str,
    baseline_hash: str,
    manifest_hash: str,
) -> str:
    old_hits = [row for row in primary_rows if row["old_exact_match"] == "YES"]
    new_hits = [row for row in primary_rows if row["v2_exact_match"] == "YES"]
    improvements = [row["image"] for row in primary_rows if row["change_vs_old"] == "IMPROVEMENT"]
    regressions = [row["image"] for row in primary_rows if row["change_vs_old"] == "REGRESSION"]
    unresolved = [row for row in primary_rows if row["v2_exact_match"] == "NO"]
    leading = [row for row in primary_rows if row["leading_zero_expected"] == "YES"]
    leading_preserved = [row for row in leading if row["leading_zero_preserved"] == "YES"]
    gt_decimal = [
        row for row in primary_rows
        if parse_reading(row["manual_reading"])[1] is not None
    ]
    decimal_outputs = [
        row for row in primary_rows
        if decimal_status(row) == "DETECTED"
    ]
    false_decimal = [
        row for row in primary_rows
        if parse_reading(row["manual_reading"])[1] is None
        and "." in row["v2_final_reading"]
    ]

    lines = [
        "# Experimental OCR v2 — evaluation report",
        "",
        "## Protocol and benchmark caveat",
        "",
        f"- Primary images evaluated: **{len(primary_rows)}/40**; uncertain images: **{len(uncertain_rows)}/2**, reported separately.",
        "- The benchmark is provisional: manual readings match historical labels and historical review code copied predictions for YES rows. Results are experimental, not independent proof of accuracy.",
        "- The old side uses the saved `results/ocr_validation_predictions.csv`; no old predictions were regenerated or overwritten. The v2 side reruns the same YOLO checkpoint on the same image files at confidence 0.25.",
        "- Exact match compares the full digit sequence with leading zeros preserved and decimal position separately. Unknown/partial readings are incorrect. No per-digit accuracy is reported because candidate-to-label alignment is not established.",
        f"- SHA-256: model `{model_hash}`; manual labels `{manual_hash}`; baseline predictions `{baseline_hash}`; manifest `{manifest_hash}`.",
        "",
        "## Algorithm summary",
        "",
        "V2 applies CLAHE and edge-preserving/median denoising, tests both adaptive-threshold polarities, selects foreground by density and component structure, filters tiny connected components, estimates a digit band with a horizontal profile, then segments from a smoothed vertical profile with scale-relative gap bridging and valley-based splitting. Candidates are aspect-preservingly normalized with padding. The classifier reuses the known seven-segment digit templates but samples jittered windows, scores all templates, and rejects weak/ambiguous results. Decimal components are detected separately and associated only when placement is unambiguous.",
        "",
        "This differs from production’s fixed crop/Otsu preprocessing and fixed pixel projection/gap rules. It is an experiment, not yet evidence of improvement.",
        "",
        "## Exact-reading results",
        "",
        "| Metric | Old saved baseline | Experimental v2 |",
        "|---|---:|---:|",
        f"| Exact readings | {len(old_hits)}/40 ({100*len(old_hits)/40:.1f}%) | {len(new_hits)}/40 ({100*len(new_hits)/40:.1f}%) |",
        f"| Correct | {len(old_hits)} | {len(new_hits)} |",
        f"| Incorrect | {40-len(old_hits)} | {40-len(new_hits)} |",
        f"| Detection failures | {old_stage_counts['DETECTION_FAILURE']} | {stage_counts['DETECTION_FAILURE']} |",
        f"| Segmentation failures | {old_stage_counts['SEGMENTATION_FAILURE']} | {stage_counts['SEGMENTATION_FAILURE']} |",
        f"| Digit decoding failures | {old_stage_counts['DIGIT_DECODING_FAILURE']} | {stage_counts['DIGIT_DECODING_FAILURE']} |",
        "",
        "Stage assignment: no display → detection; exact final reading → correct; otherwise candidate count differing from the three numeric digits → segmentation; otherwise → decoding. Candidate-count mismatch is a proxy, not proof of a split/merge cause.",
        "",
        f"- Improvements over old: **{len(improvements)}** — {', '.join(improvements) if improvements else 'none'}.",
        f"- Regressions (old correct, v2 incorrect): **{len(regressions)}** — {', '.join(regressions) if regressions else 'none'}.",
        f"- Both correct: {sum(row['change_vs_old'] == 'BOTH_CORRECT' for row in primary_rows)}; both incorrect: {sum(row['change_vs_old'] == 'BOTH_INCORRECT' for row in primary_rows)}.",
        "",
        "## Decimal and leading-zero checks",
        "",
        f"- Decimal ground-truth readings: {len(gt_decimal)}; v2 exact full-reading matches: {sum(row['v2_exact_match'] == 'YES' for row in gt_decimal)}/{len(gt_decimal)}.",
        f"- V2 marked a decimal component detected on {len(decimal_outputs)}/40 primary images; false decimal insertions in final readings for non-decimal labels: {len(false_decimal)}.",
        f"- Leading-zero truths: {len(leading)}; v2 partial/final recognized sequences retained the first zero on {len(leading_preserved)}/{len(leading)}; exact readings among those: {sum(row['v2_exact_match'] == 'YES' for row in leading)}/{len(leading)}.",
        "- Decimal component detection and digit segmentation remain separate; candidate positions are not counted as decimal successes unless the final reading is exact.",
        "",
        "## Uncertain diagnostic set",
        "",
    ]
    for row in uncertain_rows:
        lines.append(
            f"- `{row['image']}` (manual `{row['manual_reading']}`): v2 status `{row['v2_status']}`, "
            f"partial `{row['v2_partial_reading']}`, final `{row['v2_final_reading'] or '(none)'}`; "
            f"{row['v2_failure_reason'] or 'no reported failure'}."
        )
    lines += [
        "",
        "## Unresolved primary cases",
        "",
    ]
    for row in unresolved:
        lines.append(
            f"- `{row['image']}`: manual `{row['manual_reading']}`, old `{row['old_prediction'] or '(empty)'}`, "
            f"v2 `{row['v2_final_reading'] or row['v2_partial_reading'] or '(empty)'}` "
            f"({row['v2_failure_stage']}); {row['v2_failure_reason'] or 'recognized output differs from manual reading'}."
        )
    if not unresolved:
        lines.append("- None.")
    lines += [
        "",
        "## Limitations",
        "",
        "- The model checkpoint and current baseline CSV are used as supplied; the baseline CSV and review snapshot previously differed on many rows. No run timestamp is available for the old predictions.",
        "- The manual benchmark is provisional and historical label contamination is known. Do not tune thresholds against these 40 images.",
        "- Adaptive thresholding and component heuristics can remove faint strokes, preserve reflections as candidates, or split/merge touching digits. The per-candidate CSVs expose geometry and confidence for review.",
        "- The template matcher is hand-engineered, not trained or calibrated. Confidence is a ranking diagnostic, not a probability of correctness.",
        "- Decimal detection is based on compact connected components; a decimal merged into a digit or hidden by thresholding may be missed.",
        "",
        "## Reproducibility",
        "",
        "Run from the repository root with `python -m scripts.experimental_ocr.evaluate`. The script refuses to overwrite an existing output directory and only writes beneath `scripts/experimental_ocr/`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PACKAGE_DIR / "evaluation_outputs",
        help="New output directory beneath scripts/experimental_ocr (must not exist).",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(PACKAGE_DIR.resolve())
    except ValueError as error:
        raise ValueError("Evaluation outputs must remain under scripts/experimental_ocr.") from error
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation directory: {output_dir}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO checkpoint is missing: {MODEL_PATH}")

    manual_fields, manual_rows = read_csv(MANUAL_CSV)
    manifest_fields, manifest_rows = read_csv(MANIFEST_CSV)
    baseline_fields, baseline_rows = read_csv(BASELINE_CSV)
    if manual_fields != ["image", "true_reading", "display_visible", "notes"]:
        raise ValueError(f"Unexpected manual CSV header: {manual_fields}")
    if "include_in_primary_benchmark" not in manifest_fields:
        raise ValueError("Benchmark manifest lacks inclusion decisions.")
    if not {"image", "status", "prediction", "digit_count"}.issubset(baseline_fields):
        raise ValueError(f"Baseline CSV lacks required columns: {baseline_fields}")

    manual_map = {row["image"]: row for row in manual_rows}
    baseline_map = {row["image"]: row for row in baseline_rows}
    if len(manual_map) != 42 or len(baseline_map) != 42:
        raise ValueError("Expected 42 unique manual rows and 42 unique baseline rows.")
    if set(manual_map) != set(baseline_map):
        raise ValueError("Manual labels and baseline predictions do not join one-to-one.")
    primary_names = [
        row["image"] for row in manifest_rows
        if row["include_in_primary_benchmark"] == "YES"
    ]
    uncertain_names = [
        row["image"] for row in manifest_rows
        if row["display_visible"] == "UNCERTAIN"
    ]
    if len(primary_names) != 40 or len(uncertain_names) != 2:
        raise ValueError("Expected exactly 40 primary candidates and 2 uncertain images.")
    if len(set(primary_names + uncertain_names)) != 42:
        raise ValueError("Benchmark manifest has duplicated or overlapping image rows.")
    for name in primary_names + uncertain_names:
        if name not in manual_map or not (IMAGE_DIR / name).is_file():
            raise FileNotFoundError(f"Required benchmark image/label is missing: {name}")
        if parse_reading(manual_map[name]["true_reading"]) is None:
            raise ValueError(f"Malformed manual reading for {name}.")

    old_stages = Counter()
    for name in primary_names:
        old = baseline_map[name]
        old_stages[failure_stage(
            old["status"],
            int(old["digit_count"]),
            manual_map[name]["true_reading"],
            old["prediction"],
        )] += 1
    if (
        sum(old_stages[stage] for stage in (
            "DETECTION_FAILURE", "SEGMENTATION_FAILURE",
            "DIGIT_DECODING_FAILURE", "CORRECT_READING",
        )) != 40
    ):
        raise ValueError("Baseline stage classification did not cover all 40 rows.")
    expected_baseline = {
        "DETECTION_FAILURE": 5,
        "SEGMENTATION_FAILURE": 21,
        "DIGIT_DECODING_FAILURE": 10,
        "CORRECT_READING": 4,
    }
    if any(old_stages[key] != value for key, value in expected_baseline.items()):
        raise ValueError(f"Saved baseline differs from validated baseline: {dict(old_stages)}")

    source_paths = [
        MANUAL_CSV,
        MANIFEST_CSV,
        BASELINE_CSV,
        MODEL_PATH,
        *(IMAGE_DIR / name for name in primary_names + uncertain_names),
    ]
    hashes_before = {str(path): sha256(path) for path in source_paths}
    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH))
    primary_results = []
    uncertain_results = []
    digit_rows = []
    for name in primary_names:
        result = recognize_image(IMAGE_DIR / name, model, CONFIDENCE)
        row = row_for_result(name, manual_map[name]["true_reading"], baseline_map[name], result)
        primary_results.append(row)
        digit_rows.extend(digit_diagnostic_rows(name, manual_map[name]["true_reading"], result))
        print(f"Primary {len(primary_results)}/40: {name} -> {row['v2_final_reading'] or row['v2_partial_reading'] or '(none)'}")
    for name in uncertain_names:
        result = recognize_image(IMAGE_DIR / name, model, CONFIDENCE)
        row = row_for_result(name, manual_map[name]["true_reading"], baseline_map[name], result)
        uncertain_results.append(row)
        digit_rows.extend(digit_diagnostic_rows(name, manual_map[name]["true_reading"], result))
        print(f"Uncertain {len(uncertain_results)}/2: {name} -> {row['v2_final_reading'] or row['v2_partial_reading'] or '(none)'}")

    v2_stages = Counter(row["v2_failure_stage"] for row in primary_results)
    report = build_report(
        primary_results,
        uncertain_results,
        v2_stages,
        old_stages,
        hashes_before[str(MODEL_PATH)],
        hashes_before[str(MANUAL_CSV)],
        hashes_before[str(BASELINE_CSV)],
        hashes_before[str(MANIFEST_CSV)],
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    per_image_fields = list(primary_results[0].keys())
    digit_fields = list(digit_rows[0].keys()) if digit_rows else [
        "image", "manual_reading_for_image_only", "candidate_index",
        "bbox_xyxy_in_display_crop", "aspect_ratio", "foreground_density",
        "component_count", "candidate_quality", "split_by_projection_valley",
        "recognized_digit", "confidence", "activation_pattern",
        "segment_occupancy_json", "normalized_segment_strength_json",
        "best_template_cost", "template_margin", "rejection_reason",
    ]
    write_csv(output_dir / "per_image_comparison.csv", per_image_fields, primary_results)
    write_csv(output_dir / "per_digit_diagnostics.csv", digit_fields, digit_rows)
    write_csv(output_dir / "uncertain_diagnostics.csv", per_image_fields, uncertain_results)
    (output_dir / "evaluation_report.md").write_text(report, encoding="utf-8", newline="\n")

    hashes_after = {str(path): sha256(path) for path in source_paths}
    if hashes_after != hashes_before:
        raise RuntimeError("A model, image, manual label, manifest, or baseline file changed during evaluation.")
    exact_count = sum(row["v2_exact_match"] == "YES" for row in primary_results)
    old_count = sum(row["old_exact_match"] == "YES" for row in primary_results)
    if len(primary_results) != 40 or len(uncertain_results) != 2:
        raise RuntimeError("Evaluation did not process exactly 40 primary and 2 uncertain images.")
    if len(list(output_dir.iterdir())) != 4:
        raise RuntimeError("Unexpected files were created in the evaluation output directory.")
    print(f"Results: old={old_count}/40 v2={exact_count}/40 stages={dict(v2_stages)}")
    print(f"Output directory: {output_dir}")
    print("Source hashes unchanged: yes")


if __name__ == "__main__":
    main()
