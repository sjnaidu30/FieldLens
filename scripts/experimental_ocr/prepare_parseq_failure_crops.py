
"""Generate content-aware and normalized crops for PARSeq failure analysis.

Reads the existing PARSeq failure inspection manifest.
Original YOLO crops are read-only.

Outputs:
    crop_variants_run01/
        tight_crops/
        normalized_32x128/
        crop_variants_manifest.csv
        comparison_contact_sheet.png
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]

INSPECTION_DIR = (
    ROOT / "results" / "parseq_failure_inspection_2026-12-17"
)

INPUT_MANIFEST = INSPECTION_DIR / "inspection_manifest.csv"

OUTPUT_DIR = INSPECTION_DIR / "crop_variants_run01"

TARGET_WIDTH = 128
TARGET_HEIGHT = 32

X_PADDING_RATIO = 0.06
Y_PADDING_RATIO = 0.15

CELL_WIDTH = 360
ROW_HEIGHT = 125
HEADER_HEIGHT = 35


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_manifest() -> list[dict[str, str]]:
    with INPUT_MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        rows = list(csv.DictReader(stream))

    return [
        row for row in rows
        if row["parseq_status"] == "OCR_RESULT"
        and row["detection_status"] == "CROP_READY"
    ]


def find_content_bbox(
    image: np.ndarray,
) -> tuple[int, int, int, int, float, int]:
    """Find significant foreground components using Otsu thresholding."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    threshold, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    total_pixels = binary.size
    white_pixels = cv2.countNonZero(binary)

    # Treat the minority intensity class as foreground.
    if white_pixels > total_pixels / 2:
        foreground = cv2.bitwise_not(binary)
    else:
        foreground = binary

    component_count, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8,
        )
    )

    min_area = max(
        3,
        round(total_pixels * 0.0002),
    )

    components = [
        stats[index]
        for index in range(1, component_count)
        if stats[index, cv2.CC_STAT_AREA] >= min_area
    ]

    height, width = gray.shape

    if not components:
        return 0, 0, width, height, threshold, min_area

    x1 = min(component[cv2.CC_STAT_LEFT] for component in components)
    y1 = min(component[cv2.CC_STAT_TOP] for component in components)

    x2 = max(
        component[cv2.CC_STAT_LEFT]
        + component[cv2.CC_STAT_WIDTH]
        for component in components
    )

    y2 = max(
        component[cv2.CC_STAT_TOP]
        + component[cv2.CC_STAT_HEIGHT]
        for component in components
    )

    return x1, y1, x2, y2, threshold, min_area


def crop_with_padding(
    image: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int], float, int]:

    height, width = image.shape[:2]

    x1, y1, x2, y2, threshold, min_area = find_content_bbox(image)

    content_width = x2 - x1
    content_height = y2 - y1

    pad_x = max(2, round(content_width * X_PADDING_RATIO))
    pad_y = max(2, round(content_height * Y_PADDING_RATIO))

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)

    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    candidate = image[y1:y2, x1:x2].copy()

    return candidate, (x1, y1, x2, y2), threshold, min_area


def normalize_crop(image: np.ndarray) -> np.ndarray:
    """Resize with aspect ratio preserved and background padding."""

    height, width = image.shape[:2]

    scale = min(
        TARGET_WIDTH / width,
        TARGET_HEIGHT / height,
    )

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    interpolation = (
        cv2.INTER_CUBIC
        if scale > 1
        else cv2.INTER_AREA
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation,
    )

    # Estimate background from the crop border.
    border = np.concatenate([
        image[0, :, :],
        image[-1, :, :],
        image[:, 0, :],
        image[:, -1, :],
    ])

    background = np.median(
        border,
        axis=0,
    ).astype(np.uint8)

    canvas = np.empty(
        (TARGET_HEIGHT, TARGET_WIDTH, 3),
        dtype=np.uint8,
    )

    canvas[:] = background

    x_offset = (TARGET_WIDTH - new_width) // 2
    y_offset = (TARGET_HEIGHT - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width,
    ] = resized

    return canvas


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save image: {path}")


def make_contact_sheet(records: list[dict]) -> Path:

    columns = [
        ("Original", "source_path"),
        ("Content crop", "tight_path"),
        ("Normalized 128x32", "normalized_path"),
    ]

    sheet = Image.new(
        "RGB",
        (
            CELL_WIDTH * len(columns),
            HEADER_HEIGHT + ROW_HEIGHT * len(records),
        ),
        "white",
    )

    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, (label, _) in enumerate(columns):
        draw.text(
            (index * CELL_WIDTH + 8, 10),
            label,
            fill="black",
            font=font,
        )

    for row_index, record in enumerate(records):

        y_offset = HEADER_HEIGHT + row_index * ROW_HEIGHT

        label = (
            f"{record['image']} | "
            f"GT={record['truth']} | "
            f"PARSeq={record['prediction']}"
        )

        draw.text(
            (8, y_offset + 3),
            label,
            fill="black",
            font=font,
        )

        for column_index, (_, key) in enumerate(columns):

            path = Path(record[key])

            image = cv2.imread(str(path))

            if image is None:
                raise RuntimeError(f"Could not read preview: {path}")

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )

            h, w = rgb.shape[:2]

            max_width = CELL_WIDTH - 16
            max_height = ROW_HEIGHT - 32

            scale = min(max_width / w, max_height / h)

            preview_width = max(1, round(w * scale))
            preview_height = max(1, round(h * scale))

            preview = cv2.resize(
                rgb,
                (preview_width, preview_height),
                interpolation=(
                    cv2.INTER_NEAREST
                    if scale > 1
                    else cv2.INTER_AREA
                ),
            )

            preview_image = Image.fromarray(preview)

            x_offset = (
                column_index * CELL_WIDTH
                + (CELL_WIDTH - preview_width) // 2
            )

            preview_y = (
                y_offset + 27
                + (max_height - preview_height) // 2
            )

            sheet.paste(
                preview_image,
                (x_offset, preview_y),
            )

    output_path = OUTPUT_DIR / "comparison_contact_sheet.png"

    sheet.save(output_path)

    return output_path


def main() -> None:

    if not INPUT_MANIFEST.is_file():
        raise FileNotFoundError(INPUT_MANIFEST)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_DIR}"
        )

    manifest = read_manifest()

    if len(manifest) != 9:
        raise ValueError(
            f"Expected 9 recognition failure crops, found {len(manifest)}"
        )

    # Validate all source images before creating output.
    for row in manifest:

        source = Path(row["inspection_image"])

        if not source.is_file():
            raise FileNotFoundError(source)

        if not row["truth"]:
            raise ValueError(
                f"Missing ground truth for {row['image']}"
            )

    (OUTPUT_DIR / "tight_crops").mkdir(
        parents=True,
        exist_ok=False,
    )

    (OUTPUT_DIR / "normalized_32x128").mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    for index, row in enumerate(manifest, start=1):

        source_path = Path(row["inspection_image"])

        original = cv2.imread(str(source_path))

        if original is None:
            raise RuntimeError(
                f"Could not decode image: {source_path}"
            )

        tight, bbox, threshold, min_area = crop_with_padding(original)

        normalized = normalize_crop(tight)

        stem = f"{index:02d}_{source_path.stem}"

        tight_path = OUTPUT_DIR / "tight_crops" / f"{stem}_tight.png"

        normalized_path = (
            OUTPUT_DIR
            / "normalized_32x128"
            / f"{stem}_normalized.png"
        )

        save_image(tight_path, tight)
        save_image(normalized_path, normalized)

        record = {
            "image": row["image"],
            "truth": row["truth"],
            "prediction": row["parseq_prediction"],
            "source_path": str(source_path),
            "source_sha256": sha256(source_path),
            "tight_path": str(tight_path),
            "tight_sha256": sha256(tight_path),
            "normalized_path": str(normalized_path),
            "normalized_sha256": sha256(normalized_path),
            "crop_x1": bbox[0],
            "crop_y1": bbox[1],
            "crop_x2": bbox[2],
            "crop_y2": bbox[3],
            "otsu_threshold": threshold,
            "minimum_component_area": min_area,
            "original_width": original.shape[1],
            "original_height": original.shape[0],
            "tight_width": tight.shape[1],
            "tight_height": tight.shape[0],
            "normalized_width": TARGET_WIDTH,
            "normalized_height": TARGET_HEIGHT,
        }

        records.append(record)

        print(
            f"[{index}/9] {row['image']}: "
            f"original={original.shape[1]}x{original.shape[0]}, "
            f"tight={tight.shape[1]}x{tight.shape[0]}, "
            f"normalized={TARGET_WIDTH}x{TARGET_HEIGHT}"
        )

    manifest_path = OUTPUT_DIR / "crop_variants_manifest.csv"

    with manifest_path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)

    contact_sheet = make_contact_sheet(records)

    print("\n========== CROP PREPARATION COMPLETE ==========")
    print(f"Images processed: {len(records)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Manifest: {manifest_path}")
    print(f"Contact sheet: {contact_sheet}")
    print("Original crops were not modified.")


if __name__ == "__main__":
    main()
