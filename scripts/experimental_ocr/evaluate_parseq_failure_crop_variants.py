
from __future__ import annotations

import csv
import hashlib
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.fieldlens.recognition.parseq import ParseqRecognizer


INSPECTION_DIR = ROOT / "results" / "parseq_failure_inspection_2026-12-17"
VARIANT_DIR = INSPECTION_DIR / "crop_variants_run01"

VARIANT_MANIFEST = VARIANT_DIR / "crop_variants_manifest.csv"

OUTPUT_CSV = VARIANT_DIR / "inference_comparison.csv"
OUTPUT_REPORT = VARIANT_DIR / "inference_report.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def predict(recognizer: ParseqRecognizer, path: Path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Cannot decode image: {path}")

    start = time.perf_counter()
    prediction, confidences = recognizer.predict(image)
    elapsed = time.perf_counter() - start

    return prediction, elapsed


def main() -> None:
    if not VARIANT_MANIFEST.is_file():
        raise FileNotFoundError(VARIANT_MANIFEST)

    if OUTPUT_CSV.exists() or OUTPUT_REPORT.exists():
        raise FileExistsError(
            "Refusing to overwrite existing inference results."
        )

    rows = read_csv(VARIANT_MANIFEST)

    if len(rows) != 9:
        raise ValueError(f"Expected 9 images, found {len(rows)}")

    # Validate all inputs and provenance before loading the model.
    for row in rows:
        for path_key, hash_key in (
            ("source_path", "source_sha256"),
            ("tight_path", "tight_sha256"),
            ("normalized_path", "normalized_sha256"),
        ):
            path = Path(row[path_key])

            if not path.is_file():
                raise FileNotFoundError(path)

            if sha256(path) != row[hash_key]:
                raise ValueError(f"Hash mismatch: {path}")

    print("Input integrity checks: PASSED (27/27)")
    print("Loading production PARSeq recognizer...")

    recognizer = ParseqRecognizer(device="cpu")

    results = []

    variants = (
        ("original", "source_path"),
        ("tight", "tight_path"),
        ("normalized", "normalized_path"),
    )

    for index, row in enumerate(rows, start=1):
        result = {
            "image": row["image"],
            "truth": row["truth"],
            "inspection_prediction": row["prediction"],
        }

        print(f"\n[{index}/9] {row['image']} | truth={row['truth']}")

        for variant_name, path_key in variants:
            path = Path(row[path_key])

            prediction, elapsed = predict(recognizer, path)

            exact = prediction == row["truth"]

            result[f"{variant_name}_prediction"] = prediction
            result[f"{variant_name}_exact"] = "YES" if exact else "NO"
            result[f"{variant_name}_seconds"] = f"{elapsed:.4f}"

            print(
                f"  {variant_name:12s}: "
                f"{prediction!r:12s} "
                f"exact={exact} "
                f"time={elapsed:.4f}s"
            )

        result["original_matches_inspection"] = (
            "YES"
            if result["original_prediction"] == row["prediction"]
            else "NO"
        )

        results.append(result)

    fields = list(results[0].keys())

    with OUTPUT_CSV.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    original_correct = sum(
        r["original_exact"] == "YES" for r in results
    )
    tight_correct = sum(
        r["tight_exact"] == "YES" for r in results
    )
    normalized_correct = sum(
        r["normalized_exact"] == "YES" for r in results
    )

    report = [
        "# PARSeq Failure Crop Variant Evaluation",
        "",
        "## Experimental setup",
        "",
        "- Images: 9 existing recognition failures",
        "- Checkpoint: pretrained PARSeq",
        "- Device: CPU",
        "- All variants use ParseqRecognizer and its production preprocessing.",
        "- No character cleanup or prediction post-processing.",
        "- Original inputs and model weights remain unchanged.",
        "",
        "## Exact-reading results",
        "",
        "| Variant | Exact readings | Accuracy |",
        "|---|---:|---:|",
        f"| Original | {original_correct}/9 | {original_correct / 9:.1%} |",
        f"| Content crop | {tight_correct}/9 | {tight_correct / 9:.1%} |",
        f"| Normalized | {normalized_correct}/9 | {normalized_correct / 9:.1%} |",
        "",
        "## Per-image results",
        "",
        "| Image | Truth | Original | Tight | Normalized |",
        "|---|---|---|---|---|",
    ]

    for r in results:
        report.append(
            f"| {r['image']} | {r['truth']} "
            f"| {r['original_prediction']} "
            f"| {r['tight_prediction']} "
            f"| {r['normalized_prediction']} |"
        )

    report.extend([
        "",
        "## Interpretation",
        "",
        "This is a targeted diagnostic subset, not an independent accuracy estimate.",
        "Compare original, tight and normalized predictions per image.",
        "The original prediction should match the inspection manifest before",
        "the experiment is considered a strict reproduction.",
        "",
        "## Timing",
        "",
    ])

    for name in ("original", "tight", "normalized"):
        average = sum(
            float(r[f"{name}_seconds"]) for r in results
        ) / len(results)

        report.append(f"- {name}: {average:.4f} seconds/image")

    report_path_text = "\n".join(report) + "\n"
    OUTPUT_REPORT.write_text(report_path_text, encoding="utf-8")

    print("\n========== EXACT-READING COMPARISON ==========")
    print(f"Original:    {original_correct}/9")
    print(f"Tight crop:  {tight_correct}/9")
    print(f"Normalized:  {normalized_correct}/9")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Report: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
