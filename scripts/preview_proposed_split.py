import cv2

path = r"results\preprocessed\EN (2)\08_digit_otsu.jpg"
image = cv2.imread(path, 0)

if image is None:
    raise FileNotFoundError(path)

preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

# Existing candidate boundaries
cv2.line(preview, (229, 0), (229, 180), (0, 255, 0), 1)
cv2.line(preview, (339, 0), (339, 180), (0, 255, 0), 1)

# Proposed split
cv2.line(preview, (302, 0), (302, 180), (0, 0, 255), 2)

output = r"results\diagnostics\EN2_proposed_split_302.jpg"
cv2.imwrite(output, preview)

print("Saved:", output)
