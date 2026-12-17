from pathlib import Path
import cv2
import numpy as np
import argparse
# Seven-segment regions, expressed as normalized coordinates.
# Each region samples the expected location of one segment.
SEGMENTS = {
   "a": (0.25, 0.05, 0.75, 0.22),  # Top
   "b": (0.78, 0.18, 0.95, 0.45),  # Upper right
   "c": (0.78, 0.55, 0.95, 0.82),  # Lower right
   "d": (0.25, 0.78, 0.75, 0.95),  # Bottom
   "e": (0.05, 0.55, 0.22, 0.82),  # Lower left
   "f": (0.05, 0.18, 0.22, 0.45),  # Upper left
   "g": (0.25, 0.42, 0.75, 0.58),  # Middle
}
DIGIT_MAP = {
   frozenset("abcdef"): "0",
   frozenset("bc"): "1",
   frozenset("abdeg"): "2",
   frozenset("abcdg"): "3",
   frozenset("bcfg"): "4",
   frozenset("acdfg"): "5",
   frozenset("acdefg"): "6",
   frozenset("abc"): "7",
   frozenset("abcdefg"): "8",
   frozenset("abcdfg"): "9",
}

def decode_digit(image_path, threshold=0.25):
   image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
   if image is None:
       raise FileNotFoundError(f"Cannot read: {image_path}")
   height, width = image.shape
   aspect_ratio = width / height
   # A seven-segment "1" has a distinctly narrow shape.
   # Detect it using geometry before applying standard segment zones.
   if aspect_ratio < 0.40:
       return "1", {"aspect_ratio": aspect_ratio}, ["narrow_shape"]
   # Convert dark LCD segments into white foreground.
   _, binary = cv2.threshold(
       image, 0, 255,
       cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
   )
   height, width = binary.shape
   active_segments = []
   scores = {}
   for name, (x1, y1, x2, y2) in SEGMENTS.items():
       left = int(x1 * width)
       top = int(y1 * height)
       right = int(x2 * width)
       bottom = int(y2 * height)
       region = binary[top:bottom, left:right]
       occupancy = np.count_nonzero(region) / region.size
       scores[name] = occupancy
       if occupancy >= threshold:
           active_segments.append(name)
   pattern = frozenset(active_segments)
   digit = DIGIT_MAP.get(pattern, "?")
   return digit, scores, active_segments


def main():
   parser = argparse.ArgumentParser()
   parser.add_argument(
       "--input",
       default="results/segmented_digits",
       help="Folder containing digit_1.jpg, digit_2.jpg, etc."
   )
   parser.add_argument(
       "--threshold",
       type=float,
       default=0.25
   )
   args = parser.parse_args()
   folder = Path(args.input)
   files = sorted(
       folder.glob("digit_*.jpg"),
       key=lambda p: int(p.stem.split("_")[-1])
   )
   if not files:
       print(f"No digit images found in: {folder}")
       return
   decoded = []
   print("\n========== FIELDLENS DECODER ==========")
   for file in files:
       digit, scores, active = decode_digit(
           file, args.threshold
       )
       decoded.append(digit)
       print(f"\n{file.name}")
       print(f"Active segments: {''.join(active)}")
       print(f"Decoded digit: {digit}")
       for segment, score in scores.items():
           print(f"  {segment}: {score:.2f}")
   print("\n=======================================")
   print("Recognized display:", "".join(decoded))
   print("=======================================\n")

if __name__ == "__main__":
   main()