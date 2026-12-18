
from pathlib import Path
import csv

import cv2
from ultralytics import YOLO

from .compare_parseq_baseline import (
    ROOT,
    IMAGE_DIR,
    MODEL_PATH,
    OUTPUT_DIR,
    extract_display_crop,
)

RESULTS_CSV = OUTPUT_DIR / "paired_predictions.csv"
EXPORT_DIR = ROOT / "results" / "parseq_failure_inspection_2026-12-17"


def main():
    if not RESULTS_CSV.is_file():
        raise FileNotFoundError(RESULTS_CSV)

    if EXPORT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing directory: {EXPORT_DIR}"
        )

    with RESULTS_CSV.open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        rows = list(csv.DictReader(stream))

    failures = [
        row for row in rows
        if row["benchmark_group"] == "PRIMARY"
        and row["parseq_correct"] == "False"
    ]

    EXPORT_DIR.mkdir(parents=True)

    crop_dir = EXPORT_DIR / "detected_crops"
    original_dir = EXPORT_DIR / "no_display_originals"

    crop_dir.mkdir()
    original_dir.mkdir()

    detector = YOLO(str(MODEL_PATH))
    metadata = []

    for index, row in enumerate(failures, start=1):
        name = row["image"]
        image_path = IMAGE_DIR / name
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        crop, confidence, status = extract_display_crop(
            detector,
            image,
        )

        safe_name = f"{index:02d}_{Path(name).stem}"

        if crop is not None:
            output_path = crop_dir / f"{safe_name}.png"

            if not cv2.imwrite(str(output_path), crop):
                raise RuntimeError(
                    f"Could not save crop: {output_path}"
                )

            saved_path = str(output_path)
        else:
            output_path = original_dir / f"{safe_name}.png"

            if not cv2.imwrite(str(output_path), image):
                raise RuntimeError(
                    f"Could not save original: {output_path}"
                )

            saved_path = str(output_path)

        metadata.append({
            "image": name,
            "truth": row["true_reading"],
            "parseq_prediction": row["parseq_prediction"],
            "parseq_status": row["parseq_status"],
            "detection_status": status,
            "detection_confidence": (
                confidence if confidence is not None else ""
            ),
            "inspection_image": saved_path,
        })

        print(f"[{index}/{len(failures)}] {name}: {status}")

    metadata_path = EXPORT_DIR / "inspection_manifest.csv"

    with metadata_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(metadata[0].keys()),
        )
        writer.writeheader()
        writer.writerows(metadata)

    print("\nFailure image export complete.")
    print(f"Detected crops: {crop_dir}")
    print(f"No-display originals: {original_dir}")
    print(f"Manifest: {metadata_path}")


if __name__ == "__main__":
    main()

from pathlib import Path
import csv

import cv2
from ultralytics import YOLO

from compare_parseq_baseline import (
    ROOT,
    IMAGE_DIR,
    MODEL_PATH,
    OUTPUT_DIR,
    extract_display_crop,
)

RESULTS_CSV = OUTPUT_DIR / "paired_predictions.csv"
EXPORT_DIR = ROOT / "results" / "parseq_failure_inspection_2026-12-17"


def main():
    if not RESULTS_CSV.is_file():
        raise FileNotFoundError(RESULTS_CSV)

    if EXPORT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing directory: {EXPORT_DIR}"
        )

    with RESULTS_CSV.open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        rows = list(csv.DictReader(stream))

    failures = [
        row for row in rows
        if row["benchmark_group"] == "PRIMARY"
        and row["parseq_correct"] == "False"
    ]

    EXPORT_DIR.mkdir(parents=True)

    crop_dir = EXPORT_DIR / "detected_crops"
    original_dir = EXPORT_DIR / "no_display_originals"

    crop_dir.mkdir()
    original_dir.mkdir()

    detector = YOLO(str(MODEL_PATH))
    metadata = []

    for index, row in enumerate(failures, start=1):
        name = row["image"]
        image_path = IMAGE_DIR / name
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        crop, confidence, status = extract_display_crop(
            detector,
            image,
        )

        safe_name = f"{index:02d}_{Path(name).stem}"

        if crop is not None:
            output_path = crop_dir / f"{safe_name}.png"

            if not cv2.imwrite(str(output_path), crop):
                raise RuntimeError(
                    f"Could not save crop: {output_path}"
                )

            saved_path = str(output_path)
        else:
            output_path = original_dir / f"{safe_name}.png"

            if not cv2.imwrite(str(output_path), image):
                raise RuntimeError(
                    f"Could not save original: {output_path}"
                )

            saved_path = str(output_path)

        metadata.append({
            "image": name,
            "truth": row["true_reading"],
            "parseq_prediction": row["parseq_prediction"],
            "parseq_status": row["parseq_status"],
            "detection_status": status,
            "detection_confidence": (
                confidence if confidence is not None else ""
            ),
            "inspection_image": saved_path,
        })

        print(f"[{index}/{len(failures)}] {name}: {status}")

    metadata_path = EXPORT_DIR / "inspection_manifest.csv"

    with metadata_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(metadata[0].keys()),
        )
        writer.writeheader()
        writer.writerows(metadata)

    print("\nFailure image export complete.")
    print(f"Detected crops: {crop_dir}")
    print(f"No-display originals: {original_dir}")
    print(f"Manifest: {metadata_path}")


if __name__ == "__main__":
    main()
