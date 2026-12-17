from pathlib import Path
from collections import defaultdict
import hashlib
import csv

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "images"
DATASET = ROOT / "dataset"
PROCESSED = ROOT / "data" / "processed"
OUTPUT = ROOT / "data" / "processed" / "review_manifest.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# Hashes already in the original training/validation dataset.
existing_dataset_hashes = set()

for split in ("train", "val"):
    folder = DATASET / "images" / split
    if folder.exists():
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                existing_dataset_hashes.add(sha256(p))

# Hashes of images that already have processed labels.
already_annotated = set()
processed_images = PROCESSED / "images"
processed_labels = PROCESSED / "labels"

if processed_images.exists() and processed_labels.exists():
    for p in processed_images.iterdir():
        if (
            p.is_file()
            and p.suffix.lower() in EXTENSIONS
            and (processed_labels / f"{p.stem}.txt").exists()
            and (processed_labels / f"{p.stem}.txt").stat().st_size > 0
        ):
            already_annotated.add(sha256(p))

# Group raw files by exact content hash.
groups = defaultdict(list)

for folder in ("good", "bad"):
    source = RAW / folder
    if not source.exists():
        continue

    for p in source.iterdir():
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            groups[sha256(p)].append(p)

rows = []

for digest, paths in groups.items():
    # Skip images already in the original train/validation set.
    if digest in existing_dataset_hashes:
        continue

    # Prefer the good-folder copy as the representative when identical.
    paths.sort(key=lambda p: (p.parent.name != "good", p.name.lower()))
    representative = paths[0]

    rows.append({
        "image_id": digest[:16],
        "sha256": digest,
        "source_path": str(representative.relative_to(ROOT)),
        "duplicate_sources": " ; ".join(
            str(p.relative_to(ROOT)) for p in paths[1:]
        ),
        "review_status": (
            "ANNOTATED_EXISTING"
            if digest in already_annotated
            else "PENDING"
        ),
    })

rows.sort(key=lambda r: r["source_path"].lower())

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "image_id",
        "sha256",
        "source_path",
        "duplicate_sources",
        "review_status",
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"Unique review images: {len(rows)}")
print(f"Already annotated: {sum(r['review_status'] == 'ANNOTATED_EXISTING' for r in rows)}")
print(f"Pending review: {sum(r['review_status'] == 'PENDING' for r in rows)}")
print(f"Manifest: {OUTPUT}")
