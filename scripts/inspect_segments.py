import cv2

image = cv2.imread(

    "results/segmented_digits/16593/digit_2.jpg",

    cv2.IMREAD_GRAYSCALE

)

if image is None:

    raise FileNotFoundError("digit_2.jpg not found")

SEGMENTS = {

    "a": (0.25, 0.05, 0.75, 0.22),

    "b": (0.78, 0.18, 0.95, 0.45),

    "c": (0.78, 0.55, 0.95, 0.82),

    "d": (0.25, 0.78, 0.75, 0.95),

    "e": (0.05, 0.55, 0.22, 0.82),

    "f": (0.05, 0.18, 0.22, 0.45),

    "g": (0.25, 0.42, 0.75, 0.58),

}

_, binary = cv2.threshold(

    image, 0, 255,

    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU

)

height, width = binary.shape

review = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

for name, (x1, y1, x2, y2) in SEGMENTS.items():

    left = int(x1 * width)

    top = int(y1 * height)

    right = int(x2 * width)

    bottom = int(y2 * height)

    cv2.rectangle(

        review,

        (left, top),

        (right, bottom),

        (0, 255, 0),

        1

    )

    cv2.putText(

        review, name,

        (left, max(12, top - 3)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.4, (0, 0, 255), 1

    )

cv2.imwrite("results/digit_2_segment_review.jpg", review)

print("Saved results/digit_2_segment_review.jpg")
 