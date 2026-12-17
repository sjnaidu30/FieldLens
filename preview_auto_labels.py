import csv
from pathlib import Path
import cv2

ROOT = Path.cwd()
MANIFEST = ROOT / "data/processed/review_manifest.csv"
LABEL_DIR = ROOT / "data/processed/auto_labels"
OUT_DIR = ROOT / "data/processed/auto_previews"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

count = 0

for row in rows:
    if row["annotation_status"] != "PENDING":
        continue
    if row.get("review_decision", "").strip().upper() == "REJECT":
        continue

    image_path = ROOT / row["source_path"]
    label_path = LABEL_DIR / f'{row["image_id"]}.txt'

    if not image_path.exists() or not label_path.exists():
        continue

    image = cv2.imread(str(image_path))
    if image is None:
        continue

    h, w = image.shape[:2]

    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        name = "MULTIMETER" if int(cls) == 0 else "DISPLAY"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, name, (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
        )

    output = OUT_DIR / f'{row["image_id"]}.jpg'
    cv2.imwrite(str(output), image)
    count += 1

print(f"Previews generated: {count}")
print(f"Preview folder: {OUT_DIR}")
