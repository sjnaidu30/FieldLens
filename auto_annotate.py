import csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path.cwd()
MANIFEST = ROOT / "data/processed/review_manifest.csv"
MODEL = ROOT / "models/fieldlens/best.pt"
OUTPUT = ROOT / "data/processed/auto_labels"

OUTPUT.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL))

with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

pending = [
    row for row in rows
    if row["annotation_status"] == "PENDING"
    and row.get("review_decision", "").strip().upper() != "REJECT"
]

print(f"Pending images to process: {len(pending)}")

for index, row in enumerate(pending, 1):
    image_path = ROOT / row["source_path"]
    output_file = OUTPUT / f'{row["image_id"]}.txt'

    if not image_path.exists():
        print(f"MISSING: {image_path}")
        continue

    results = model.predict(
        source=str(image_path),
        conf=0.15,
        verbose=False
    )

    result = results[0]
    lines = []

    if result.boxes is not None:
        for box in result.boxes:
            cls = int(box.cls.item())
            x_center, y_center, width, height = box.xywhn[0].tolist()

            lines.append(
                f"{cls} {x_center:.6f} {y_center:.6f} "
                f"{width:.6f} {height:.6f}"
            )

    output_file.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8"
    )

    detected = sorted(set(
        int(box.cls.item()) for box in result.boxes
    )) if result.boxes is not None else []

    print(
        f"[{index}/{len(pending)}] {image_path.name} "
        f"| boxes={len(lines)} | classes={detected}"
    )

print(f"\nPre-annotations saved to: {OUTPUT}")
