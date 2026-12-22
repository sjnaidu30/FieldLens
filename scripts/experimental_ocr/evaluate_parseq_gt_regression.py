
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from strhub.models.utils import load_from_checkpoint


ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "dataset_expanded/images/val"
LABEL_DIR = ROOT / "dataset_expanded/labels/val"

MANIFEST = (
    ROOT / "results/benchmark_validation_2026-12-13/"
    "benchmark_manifest.csv"
)

CORRECTIONS_CSV = (
    ROOT / "results/100089_manual_bbox_corrections.csv"
)

BEST_CHECKPOINT = (
    ROOT / "data/parseq_finetuning/parseq_finetune_cpu_run01/"
    "checkpoints/epoch=1-step=196-val_accuracy=85.1064-val_NED=96.2766.ckpt"
)

SWA_CHECKPOINT = (
    ROOT / "data/parseq_finetuning/parseq_finetune_cpu_run01/"
    "checkpoints/last.ckpt"
)

OUTPUT_DIR = (
    ROOT / "results/parseq_gt_regression_2026-12-22_run03"
)

FORMAT_PATTERN = re.compile(r"^[0-9]{1,4}(?:\.[0-9]{1,3})?$")

ALLOWED_CHARS = "0123456789."


def load_benchmark():
    with MANIFEST.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    selected = [
        row for row in rows
        if row["include_in_primary_benchmark"].strip().upper() == "YES"
    ]

    if len(selected) != 40:
        raise ValueError(
            f"Expected 40 selected images, found {len(selected)}"
        )

    names = [row["image"] for row in selected]

    if len(set(names)) != 40:
        raise ValueError("Duplicate image names in selected benchmark")

    for row in selected:
        if row["display_visible"].strip().upper() != "YES":
            raise ValueError(
                f"Unexpected visibility for {row['image']}"
            )

        if not row["manual_true_reading"].strip():
            raise ValueError(
                f"Missing ground truth for {row['image']}"
            )

    return selected


def load_bbox_corrections():
    if not CORRECTIONS_CSV.is_file():
        raise FileNotFoundError(
            f"Manual correction CSV not found: {CORRECTIONS_CSV}"
        )

    with CORRECTIONS_CSV.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 5:
        raise ValueError(
            f"Expected exactly 5 manual corrections, found {len(rows)}"
        )

    corrections = {}

    required_columns = {
        "image",
        "x1",
        "y1",
        "x2",
        "y2",
        "image_width",
        "image_height",
        "ground_truth",
    }

    if not rows:
        raise ValueError("Manual correction CSV is empty")

    missing_columns = required_columns - set(rows[0].keys())

    if missing_columns:
        raise ValueError(
            f"Correction CSV missing columns: {sorted(missing_columns)}"
        )

    for row in rows:
        filename = row["image"].strip()

        if not filename:
            raise ValueError("Empty image filename in correction CSV")

        if filename in corrections:
            raise ValueError(
                f"Duplicate manual correction: {filename}"
            )

        if row["ground_truth"].strip() != "000":
            raise ValueError(
                f"Unexpected correction ground truth for {filename}: "
                f"{row['ground_truth']!r}"
            )

        try:
            x1 = int(row["x1"])
            y1 = int(row["y1"])
            x2 = int(row["x2"])
            y2 = int(row["y2"])
            image_width = int(row["image_width"])
            image_height = int(row["image_height"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid correction coordinates for {filename}"
            ) from error

        if (
            image_width <= 0
            or image_height <= 0
            or x1 < 0
            or y1 < 0
            or x2 <= x1
            or y2 <= y1
            or x2 > image_width
            or y2 > image_height
        ):
            raise ValueError(
                f"Invalid bounding box for {filename}: "
                f"({x1}, {y1}, {x2}, {y2}) "
                f"within {image_width}x{image_height}"
            )

        corrections[filename] = {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "image_width": image_width,
            "image_height": image_height,
            "ground_truth": row["ground_truth"].strip(),
        }

    return corrections


def extract_gt_crop(filename: str, corrections):
    image_path = IMAGE_DIR / filename

    if not image_path.is_file():
        raise FileNotFoundError(f"Missing image: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {filename}")

    height, width = image.shape[:2]

    if filename in corrections:
        box = corrections[filename]

        if (
            width != box["image_width"]
            or height != box["image_height"]
        ):
            raise ValueError(
                f"Image dimensions changed for {filename}: "
                f"actual={width}x{height}, "
                f"correction={box['image_width']}x"
                f"{box['image_height']}"
            )

        x1 = box["x1"]
        y1 = box["y1"]
        x2 = box["x2"]
        y2 = box["y2"]

        crop_source = "manual"

    else:
        label_path = LABEL_DIR / f"{Path(filename).stem}.txt"

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Missing label: {label_path}"
            )

        display_boxes = []

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.strip().split()

            if len(parts) != 5:
                raise ValueError(
                    f"Malformed label in {label_path}: {line}"
                )

            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite coordinates in {label_path}"
                )

            if class_id == 1:
                display_boxes.append(values)

        if len(display_boxes) != 1:
            raise ValueError(
                f"{filename}: expected one display box, "
                f"found {len(display_boxes)}"
            )

        xc, yc, box_w, box_h = display_boxes[0]

        x1 = max(0, int((xc - box_w / 2) * width))
        y1 = max(0, int((yc - box_h / 2) * height))
        x2 = min(width, int((xc + box_w / 2) * width))
        y2 = min(height, int((yc + box_h / 2) * height))

        crop_source = "yolo"

    if (
        x1 < 0
        or y1 < 0
        or x2 > width
        or y2 > height
        or x2 <= x1
        or y2 <= y1
    ):
        raise ValueError(
            f"Invalid crop bounds for {filename}: "
            f"({x1}, {y1}, {x2}, {y2}) "
            f"within {width}x{height}"
        )

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        raise ValueError(f"Empty display crop: {filename}")

    return crop, crop_source


def make_transform(image_size):
    return T.Compose([
        T.Resize(
            image_size,
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.ToTensor(),
        T.Normalize(0.5, 0.5),
    ])


def prepare_tensor(crop, transform):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    return transform(pil_image).unsqueeze(0)


def decode_logits(system, logits):
    probabilities = logits.softmax(-1)
    predictions, _ = system.tokenizer.decode(probabilities)
    return str(predictions[0])


def custom_forward(system, images, constrained=False):
    """PARSeq native-equivalent forward with optional token masking."""

    net = system.model
    tokenizer = system.tokenizer

    max_length = net.max_label_length
    batch_size = images.shape[0]
    num_steps = max_length + 1

    allowed_mask = None

    if constrained:
        allowed_ids = [tokenizer.eos_id]
        allowed_ids += [
            tokenizer._tok2ids(char)[0] for char in ALLOWED_CHARS
        ]

        if max(allowed_ids) >= net.head.out_features:
            raise ValueError(
                "Allowed token ID exceeds output vocabulary"
            )

        allowed_mask = torch.zeros(
            net.head.out_features,
            dtype=torch.bool,
            device=images.device,
        )
        allowed_mask[allowed_ids] = True

    def apply_mask(logits):
        if allowed_mask is None:
            return logits
        return logits.masked_fill(~allowed_mask, float("-inf"))

    memory = net.encode(images)

    pos_queries = (
        net.pos_queries[:, :num_steps].expand(batch_size, -1, -1)
    )

    tgt_mask = torch.triu(
        torch.ones(
            (num_steps, num_steps),
            dtype=torch.bool,
            device=images.device,
        ),
        1,
    )
    query_mask = tgt_mask.clone()

    tgt_in = torch.full(
        (batch_size, num_steps),
        tokenizer.pad_id,
        dtype=torch.long,
        device=images.device,
    )
    tgt_in[:, 0] = tokenizer.bos_id

    logits = []

    for i in range(num_steps):
        j = i + 1

        tgt_out = net.decode(
            tgt_in[:, :j],
            memory,
            tgt_mask[:j, :j],
            tgt_query=pos_queries[:, i:j],
            tgt_query_mask=query_mask[i:j, :j],
        )

        p_i = apply_mask(net.head(tgt_out))
        logits.append(p_i)

        if j < num_steps:
            tgt_in[:, j] = p_i[:, -1, :].argmax(-1)

            if (tgt_in == tokenizer.eos_id).any(dim=-1).all():
                break

    logits = torch.cat(logits, dim=1)

    if net.refine_iters:
        query_mask[
            torch.triu(
                torch.ones(
                    (num_steps, num_steps),
                    dtype=torch.bool,
                    device=images.device,
                ),
                2,
            )
        ] = 0

        bos = torch.full(
            (batch_size, 1),
            tokenizer.bos_id,
            dtype=torch.long,
            device=images.device,
        )

        for _ in range(net.refine_iters):
            tgt_in = torch.cat(
                [bos, logits[:, :-1].argmax(-1)],
                dim=1,
            )

            tgt_padding_mask = (
                (tgt_in == tokenizer.eos_id).int().cumsum(-1) > 0
            )

            tgt_out = net.decode(
                tgt_in,
                memory,
                tgt_mask,
                tgt_padding_mask,
                pos_queries,
                query_mask[:, :tgt_in.shape[1]],
            )

            logits = apply_mask(net.head(tgt_out))

    return logits


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):
        current = [i]

        for j, char_b in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_a != char_b),
            ))

        previous = current

    return previous[-1]


def calculate_metrics(rows, prediction_key):
    total_distance = 0
    total_characters = 0

    exact = 0
    valid = 0
    decimal_total = 0
    decimal_exact = 0
    integer_total = 0
    integer_exact = 0

    for row in rows:
        truth = row["ground_truth"]
        prediction = row[prediction_key]

        distance = edit_distance(truth, prediction)
        total_distance += distance
        total_characters += len(truth)

        is_exact = prediction == truth
        exact += is_exact

        valid += bool(FORMAT_PATTERN.fullmatch(prediction))

        if "." in truth:
            decimal_total += 1
            decimal_exact += is_exact
        else:
            integer_total += 1
            integer_exact += is_exact

    count = len(rows)

    return {
        "images": count,
        "exact_matches": exact,
        "exact_accuracy_percent": round(
            100 * exact / count, 2
        ),
        "character_error_rate_percent": round(
            100 * total_distance / total_characters, 2
        ),
        "format_valid": valid,
        "format_valid_percent": round(
            100 * valid / count, 2
        ),
        "decimal_exact": decimal_exact,
        "decimal_total": decimal_total,
        "integer_exact": integer_exact,
        "integer_total": integer_total,
    }


def main():
    torch.set_grad_enabled(False)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    benchmark = load_benchmark()
    corrections = load_bbox_corrections()

    benchmark_names = {row["image"] for row in benchmark}
    correction_names = set(corrections)

    unexpected = correction_names - benchmark_names

    if unexpected:
        raise ValueError(
            "Manual corrections contain images outside the benchmark: "
            f"{sorted(unexpected)}"
        )

    if len(correction_names) != 5:
        raise ValueError(
            f"Expected 5 corrected benchmark images, "
            f"found {len(correction_names)}"
        )

    for item in benchmark:
        filename = item["image"]

        if filename in corrections:
            manifest_truth = item["manual_true_reading"].strip()
            correction_truth = corrections[filename]["ground_truth"]

            if manifest_truth != correction_truth:
                raise ValueError(
                    f"Ground-truth mismatch for {filename}: "
                    f"manifest={manifest_truth}, "
                    f"correction={correction_truth}"
                )
    print(f"Selected images: {len(benchmark)}")
    print(f"Manual crop corrections: {len(corrections)}")
    print(f"YOLO crops: {len(benchmark) - len(corrections)}")

    models = {
        "pretrained": load_from_checkpoint(
            "pretrained=parseq"
        ).eval().cpu(),
        "best": load_from_checkpoint(
            str(BEST_CHECKPOINT)
        ).eval().cpu(),
        "swa": load_from_checkpoint(
            str(SWA_CHECKPOINT)
        ).eval().cpu(),
    }

    image_sizes = {
        tuple(model.hparams.img_size)
        for model in models.values()
    }

    if len(image_sizes) != 1:
        raise ValueError(
            f"Inconsistent model image sizes: {image_sizes}"
        )

    transform = make_transform(
        models["pretrained"].hparams.img_size
    )

    results = []

    for index, item in enumerate(benchmark, start=1):
        filename = item["image"]
        truth = item["manual_true_reading"].strip()

        crop, crop_source = extract_gt_crop(
            filename,
            corrections,
        )
        tensor = prepare_tensor(crop, transform)

        row = {
            "image": filename,
            "ground_truth": truth,
            "crop_source": crop_source,
            "crop_width": int(crop.shape[1]),
            "crop_height": int(crop.shape[0]),
        }

        with torch.inference_mode():
            for name in ("pretrained", "best", "swa"):
                logits = models[name](tensor)

                row[f"{name}_raw"] = decode_logits(
                    models[name],
                    logits,
                )

                # Verify custom decoder parity against native PARSeq
                # on the best checkpoint, as in the original evaluator.
                if name == "best":
                    custom_raw = custom_forward(
                        models[name],
                        tensor,
                    )

                    if not torch.equal(logits, custom_raw):
                        raise RuntimeError(
                            f"Decoder parity failed on {filename}"
                        )

                # Apply identical numeric constraints to both
                # fine-tuned checkpoints.
                if name in ("best", "swa"):
                    constrained = custom_forward(
                        models[name],
                        tensor,
                        constrained=True,
                    )

                    row[f"{name}_constrained"] = decode_logits(
                        models[name],
                        constrained,
                    )

        results.append(row)

        print(
            f"[{index:02d}/40] {filename} | "
            f"GT={truth} | crop={crop_source} | "
            f"size={crop.shape[1]}x{crop.shape[0]}"
        )

    prediction_keys = [
        "pretrained_raw",
        "best_raw",
        "best_constrained",
        "swa_raw",
        "swa_constrained",
    ]

    summary = {
        key: calculate_metrics(results, key)
        for key in prediction_keys
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    csv_path = OUTPUT_DIR / "predictions.csv"

    fieldnames = list(results[0].keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(results)

    summary_path = OUTPUT_DIR / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== REGRESSION RESULTS ===")

    for name, metrics in summary.items():
        print(f"\n{name}")

        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

    print(f"\nPredictions: {csv_path}")
    print(f"Summary: {summary_path}")
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
