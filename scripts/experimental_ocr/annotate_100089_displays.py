
from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "dataset_expanded" / "images" / "val"
OUTPUT = ROOT / "results" / "100089_manual_bbox_corrections.csv"

NAMES = [
    "1000891555.jpg",
    "1000891559.jpg",
    "1000891560.jpg",
    "1000891570.jpg",
    "1000891575.jpg",
]

SCREEN_W = 900
SCREEN_H = 750

rows = []

for name in NAMES:
    image_path = IMAGE_DIR / name
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    h, w = image.shape[:2]

    print(f"\nAnnotating {name}")
    print("Draw a rectangle around the complete LCD display.")
    print("Press SPACE or ENTER to confirm; C to cancel.")

    # Fit the original image inside the selection window.
    scale = min(SCREEN_W / w, SCREEN_H / h, 1.0)

    display_image = cv2.resize(
        image,
        (round(w * scale), round(h * scale)),
        interpolation=cv2.INTER_AREA,
    )

    dx, dy, dbw, dbh = cv2.selectROI(
        f"Annotate {name}",
        display_image,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()

    if dbw == 0 or dbh == 0:
        raise RuntimeError(f"Annotation cancelled or empty: {name}")

    # Convert coordinates back to original image resolution.
    x1 = max(0, round(dx / scale))
    y1 = max(0, round(dy / scale))
    x2 = min(w, round((dx + dbw) / scale))
    y2 = min(h, round((dy + dbh) / scale))

    bw = x2 - x1
    bh = y2 - y1

    crop = image[y1:y2, x1:x2]

    # Fit enlarged crop inside a manageable preview window.
    preview_scale = min(
        700 / crop.shape[1],
        350 / crop.shape[0],
        2.0,
    )

    preview = cv2.resize(
        crop,
        (
            max(1, round(crop.shape[1] * preview_scale)),
            max(1, round(crop.shape[0] * preview_scale)),
        ),
        interpolation=cv2.INTER_CUBIC,
    )
    cv2.imshow(f"Verify {name}", preview)
    print(f"Selected original coordinates: ({x1}, {y1}) to ({x2}, {y2})")
    print("Inspect the crop in the preview window.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    confirmation = input(
        f"Accept this rectangle for {name}? Type Y to accept: "
    ).strip().lower()

    if confirmation != "y":
        raise RuntimeError(
            f"Not accepted: {name}. No correction file written."
        )




    rows.append({
        "image": name,
        "image_width": w,
        "image_height": h,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "ground_truth": "000",
    })

# Write only after all five images are accepted.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSuccessfully saved {len(rows)} corrections.")
print(f"Output: {OUTPUT}")
