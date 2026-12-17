from pathlib import Path
import argparse
import cv2

ROOT = Path(__file__).resolve().parents[1]

def preprocess_display(image_path: Path):
   image = cv2.imread(str(image_path))
   if image is None:
       raise FileNotFoundError(f"Could not read image: {image_path}")
   # 1. Enlarge the small LCD crop.
   enlarged = cv2.resize(
       image,
       None,
       fx=3,
       fy=3,
       interpolation=cv2.INTER_CUBIC
   )
   # 2. Convert to grayscale.
   gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
   # 3. Improve local contrast.
   clahe = cv2.createCLAHE(
       clipLimit=2.0,
       tileGridSize=(8, 8)
   )
   enhanced = clahe.apply(gray)
   # 4. Reduce noise while preserving digit edges.
   denoised = cv2.bilateralFilter(
       enhanced,
       d=7,
       sigmaColor=50,
       sigmaSpace=50
   )
   # 5. Isolate the digit region.
   h, w = denoised.shape
   x1 = int(w * 0.23)
   x2 = int(w * 0.98)
   y1 = int(h * 0.10)
   y2 = int(h * 0.99)
   digit_roi = denoised[y1:y2, x1:x2]
   # 6. Threshold only the digit region.
   _, digit_otsu = cv2.threshold(
       digit_roi,
       0,
       255,
       cv2.THRESH_BINARY + cv2.THRESH_OTSU
   )
   digit_adaptive = cv2.adaptiveThreshold(
       digit_roi,
       255,
       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
       cv2.THRESH_BINARY,
       31,
       7
   )
   # 6. Global thresholding using Otsu's method.
   _, otsu = cv2.threshold(
       denoised,
       0,
       255,
       cv2.THRESH_BINARY + cv2.THRESH_OTSU
   )
   # 6. Local thresholding for uneven lighting.
   adaptive = cv2.adaptiveThreshold(
       denoised,
       255,
       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
       cv2.THRESH_BINARY,
       31,
       7
   )
   # Output directory.
   output_dir = ROOT / "results" / "preprocessed" / image_path.stem
   output_dir.mkdir(parents=True, exist_ok=True)
   outputs = {
       "01_enlarged": enlarged,
       "02_grayscale": gray,
       "03_contrast_enhanced": enhanced,
       "04_denoised": denoised,
       "05_otsu": otsu,
       "06_adaptive": adaptive,
       "07_digit_roi": digit_roi,
       "08_digit_otsu": digit_otsu,
       "09_digit_adaptive": digit_adaptive,    
   }
   for name, result in outputs.items():
       output_path = output_dir / f"{name}.jpg"
       cv2.imwrite(str(output_path), result)
       print(f"Saved: {output_path}")
   print("\nPreprocessing completed.")
   print(f"Output directory: {output_dir}")

if __name__ == "__main__":
   parser = argparse.ArgumentParser(
       description="Preprocess a FieldLens display crop."
   )
   parser.add_argument("image", help="Path to the display crop")
   args = parser.parse_args()
   image_path = Path(args.image)
   if not image_path.is_absolute():
       image_path = ROOT / image_path
   preprocess_display(image_path)