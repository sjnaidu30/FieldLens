import cv2

from pathlib import Path


# ============================================================

# 1. PROJECT PATHS

# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_IMAGE = (

    BASE_DIR

    / "data"

    / "processed"

    / "display_crops"

    / "lcd_crop.jpg"

)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "segment_decoder"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================

# 2. LOAD LCD IMAGE

# ============================================================

image = cv2.imread(str(INPUT_IMAGE))

if image is None:

    raise FileNotFoundError(

        f"Could not load LCD image: {INPUT_IMAGE}"

    )

print("Original image shape:", image.shape)


# ============================================================

# 3. CONVERT TO GRAYSCALE

# ============================================================

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ============================================================

# 4. IMPROVE LOCAL CONTRAST

# ============================================================

clahe = cv2.createCLAHE(

    clipLimit=2.0,

    tileGridSize=(8, 8)

)

enhanced = clahe.apply(gray)


# ============================================================

# 5. BINARIZE THE IMAGE

# ============================================================

# LCD segments are dark, so use THRESH_BINARY_INV.

# Dark segments become white; lighter background becomes black.

_, binary = cv2.threshold(

    enhanced,

    0,

    255,

    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU

)


# ============================================================

# 6. SAVE INTERMEDIATE RESULTS

# ============================================================

cv2.imwrite(

    str(OUTPUT_DIR / "01_grayscale.jpg"),

    gray

)

cv2.imwrite(

    str(OUTPUT_DIR / "02_enhanced.jpg"),

    enhanced

)

cv2.imwrite(

    str(OUTPUT_DIR / "03_binary.jpg"),

    binary

)

print("Preprocessing completed.")

print("Results saved to:", OUTPUT_DIR)
# ============================================================

# 7. LOCATE CONNECTED COMPONENTS

# ============================================================

num_labels, labels, stats, centroids = (

    cv2.connectedComponentsWithStats(

        binary,

        connectivity=8

    )

)

digit_candidates = []

for i in range(1, num_labels):

    x = stats[i, cv2.CC_STAT_LEFT]

    y = stats[i, cv2.CC_STAT_TOP]

    w = stats[i, cv2.CC_STAT_WIDTH]

    h = stats[i, cv2.CC_STAT_HEIGHT]

    area = stats[i, cv2.CC_STAT_AREA]

    # Ignore tiny noise and very small components.

    if area < 100:

        continue

    # Candidate components should be reasonably tall.

    if h < 15:

        continue

    digit_candidates.append((x, y, w, h, area))


# ============================================================

# 8. DRAW COMPONENT BOUNDING BOXES

# ============================================================

debug_image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

for x, y, w, h, area in digit_candidates:

    cv2.rectangle(

        debug_image,

        (x, y),

        (x + w, y + h),

        (0, 255, 0),

        2

    )

    cv2.putText(

        debug_image,

        f"{area}",

        (x, max(y - 5, 12)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.4,

        (0, 0, 255),

        1

    )


cv2.imwrite(

    str(OUTPUT_DIR / "04_components.jpg"),

    debug_image

)

print("\nConnected components found:", num_labels - 1)

print("Filtered candidates:", len(digit_candidates))

for candidate in digit_candidates:

    print(candidate)
 # ============================================================

# 9. DIGIT LOCALISATION USING VERTICAL PROJECTION

# ============================================================

height, width = binary.shape

# Ignore the top and bottom LCD frame.

y_start = int(height * 0.20)

y_end = int(height * 0.85)

digit_band = binary[y_start:y_end, :]

# Count white pixels in every column.

column_projection = cv2.countNonZero(

    digit_band

)

# Calculate the projection separately for each column.

column_counts = (

    digit_band > 0

).sum(axis=0)

# A column is active if it contains enough foreground pixels.

active_columns = column_counts > 8

# Group consecutive active columns.

digit_regions = []

start = None

for x in range(width):

    if active_columns[x] and start is None:

        start = x

    elif not active_columns[x] and start is not None:

        end = x - 1

        digit_regions.append((start, end))

        start = None

if start is not None:

    digit_regions.append((start, width - 1))


# ============================================================

# 10. VISUALISE CANDIDATE REGIONS

# ============================================================

projection_image = cv2.cvtColor(

    binary,

    cv2.COLOR_GRAY2BGR

)

for x1, x2 in digit_regions:

    cv2.rectangle(

        projection_image,

        (x1, y_start),

        (x2, y_end),

        (0, 255, 0),

        1

    )

    cv2.putText(

        projection_image,

        f"{x1}-{x2}",

        (x1, max(y_start - 5, 12)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.35,

        (0, 0, 255),

        1

    )


cv2.imwrite(

    str(OUTPUT_DIR / "05_digit_regions.jpg"),

    projection_image

)

print("\nCandidate horizontal regions:")

for region in digit_regions:

    print(region)
 # ============================================================

# 9A. FILTER NON-DIGIT REGIONS

# ============================================================

filtered_digit_regions = []

for x1, x2 in digit_regions:

    roi = binary[y_start:y_end, x1:x2]

    # Find the vertical extent of foreground pixels.

    row_projection = (roi > 0).sum(axis=1)

    active_rows = (row_projection > 2).sum()

    region_width = x2 - x1 + 1

    # Reject short regions such as the battery icon.

    if active_rows < 30:

        continue

    # Reject extremely wide regions such as the LCD border.

    if region_width > active_rows * 0.85:

        continue

    filtered_digit_regions.append((x1, x2))


# Sort from left to right.

filtered_digit_regions.sort(key=lambda region: region[0])

print("\nFiltered digit regions:")

for region in filtered_digit_regions:

    print(region)
 