import csv
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from PIL import Image, ImageTk
ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "dataset" / "images" / "val"
PREDICTIONS_FILE = ROOT / "results" / "ocr_validation_predictions.csv"
REVIEWS_FILE = ROOT / "results" / "ocr_validation_review.csv"
FIELDS = [
   "image",
   "status",
   "prediction",
   "digit_count",
   "review",
   "actual_reading",
]

def load_predictions():
   with PREDICTIONS_FILE.open(
       newline="", encoding="utf-8"
   ) as file:
       return list(csv.DictReader(file))

def save_reviews():
   REVIEWS_FILE.parent.mkdir(parents=True, exist_ok=True)
   with REVIEWS_FILE.open(
       "w", newline="", encoding="utf-8"
   ) as file:
       writer = csv.DictWriter(file, fieldnames=FIELDS)
       writer.writeheader()
       writer.writerows(records)

records = load_predictions()
if not records:
   raise RuntimeError("No OCR predictions found.")
for record in records:
   record.setdefault("review", "")
   record.setdefault("actual_reading", "")
   if record["review"] not in {"YES", "NO"}:
       record["review"] = "PENDING"
if REVIEWS_FILE.exists():
   with REVIEWS_FILE.open(
       newline="", encoding="utf-8"
   ) as file:
       saved = {
           row["image"]: row
           for row in csv.DictReader(file)
       }
   for record in records:
       previous = saved.get(record["image"])
       if previous:
           record["review"] = previous.get(
               "review", record["review"]
           )
           record["actual_reading"] = previous.get(
               "actual_reading", ""
           )

class OCRReviewApp:
   def __init__(self, root):
       self.root = root
       self.root.title("FieldLens | OCR Review")
       self.root.geometry("1050x750")
       self.root.minsize(800, 600)
       self.index = 0
       self.photo = None
       self.build_ui()
       self.show_record()
       self.root.protocol("WM_DELETE_WINDOW", self.close)
   def build_ui(self):
       container = ttk.Frame(self.root, padding=20)
       container.pack(fill="both", expand=True)
       ttk.Label(
           container,
           text="FieldLens OCR Review",
           font=("Segoe UI", 20, "bold"),
       ).pack(anchor="w")
       self.progress = ttk.Label(
           container, font=("Segoe UI", 10)
       )
       self.progress.pack(anchor="w", pady=(5, 15))
       image_frame = ttk.Frame(container)
       image_frame.pack(fill="both", expand=True)
       left = ttk.LabelFrame(
           image_frame, text="Original Image", padding=10
       )
       left.pack(side="left", fill="both", expand=True, padx=(0, 10))
       self.image_label = ttk.Label(left)
       self.image_label.pack(fill="both", expand=True)
       right = ttk.LabelFrame(
           image_frame, text="OCR Prediction", padding=20
       )
       right.pack(side="right", fill="both", expand=True)
       self.filename = ttk.Label(
           right, wraplength=350
       )
       self.filename.pack(pady=10)
       self.prediction = ttk.Label(
           right,
           text="",
           font=("Segoe UI", 34, "bold"),
       )
       self.prediction.pack(pady=25)
       self.status = ttk.Label(right)
       self.status.pack(pady=5)
       ttk.Label(
           right,
           text="Is this prediction correct?",
           font=("Segoe UI", 12, "bold"),
       ).pack(pady=(30, 12))
       buttons = ttk.Frame(right)
       buttons.pack()
       ttk.Button(
           buttons,
           text="YES - Correct",
           command=lambda: self.review("YES"),
       ).pack(side="left", padx=5)
       ttk.Button(
           buttons,
           text="NO - Incorrect",
           command=lambda: self.review("NO"),
       ).pack(side="left", padx=5)
       self.actual_frame = ttk.Frame(right)
       self.actual_frame.pack(pady=15)
       ttk.Label(
           self.actual_frame,
           text="Enter actual reading:",
       ).pack()
       self.actual_entry = ttk.Entry(
           self.actual_frame,
           font=("Segoe UI", 14),
           width=18,
       )
       self.actual_entry.pack(pady=5)
       ttk.Button(
           self.actual_frame,
           text="Save correction",
           command=self.save_correction,
       ).pack()
       navigation = ttk.Frame(container)
       navigation.pack(fill="x", pady=15)
       ttk.Button(
           navigation,
           text="Previous",
           command=self.previous,
       ).pack(side="left")
       ttk.Button(
           navigation,
           text="Next",
           command=self.next,
       ).pack(side="left", padx=10)
       ttk.Button(
           navigation,
           text="Show pending",
           command=self.show_pending,
       ).pack(side="right")
   def show_record(self):
       record = records[self.index]
       self.progress.config(
           text=f"Image {self.index + 1} / {len(records)}"
       )
       self.filename.config(text=record["image"])
       prediction = record["prediction"] or "NO PREDICTION"
       self.prediction.config(text=prediction)
       self.status.config(
           text=f"Pipeline status: {record['status']}"
       )
       image_path = IMAGE_DIR / record["image"]
       if image_path.exists():
           image = Image.open(image_path).convert("RGB")
           image.thumbnail((470, 430))
           self.photo = ImageTk.PhotoImage(image)
           self.image_label.config(image=self.photo, text="")
       else:
           self.photo = None
           self.image_label.config(
               image="", text="Image not found"
           )
       self.actual_entry.delete(0, tk.END)
       self.actual_entry.insert(
           0, record["actual_reading"]
       )
   def review(self, decision):
       record = records[self.index]
       if decision == "NO":
           record["review"] = "PENDING_CORRECTION"
           self.actual_entry.focus_set()
           messagebox.showinfo(
               "Correction required",
               "Enter the actual reading and select Save correction.",
           )
           save_reviews()
           return
       record["review"] = "YES"
       record["actual_reading"] = record["prediction"]
       save_reviews()
       self.next()
   def save_correction(self):
       actual = self.actual_entry.get().strip()
       if not actual:
           messagebox.showwarning(
               "Missing reading",
               "Enter the actual reading first.",
           )
           return
       record = records[self.index]
       record["review"] = "NO"
       record["actual_reading"] = actual
       save_reviews()
       self.next()
   def next(self):
       if self.index < len(records) - 1:
           self.index += 1
           self.show_record()
       else:
           self.show_summary()
   def previous(self):
       if self.index > 0:
           self.index -= 1
           self.show_record()
   def show_pending(self):
       for index, record in enumerate(records):
           if record["review"] not in {"YES", "NO"}:
               self.index = index
               self.show_record()
               return
       messagebox.showinfo(
           "Review complete",
           "All images have been reviewed.",
       )
   def show_summary(self):
       reviewed = sum(
           r["review"] in {"YES", "NO"} for r in records
       )
       correct = sum(
           r["review"] == "YES" for r in records
       )
       incorrect = sum(
           r["review"] == "NO" for r in records
       )
       messagebox.showinfo(
           "Review summary",
           f"Reviewed: {reviewed}/{len(records)}\n"
           f"Correct: {correct}\n"
           f"Incorrect: {incorrect}\n"
           f"Pending: {len(records) - reviewed}\n\n"
           f"Saved to:\n{REVIEWS_FILE}",
       )
   def close(self):
       save_reviews()
       self.root.destroy()

if __name__ == "__main__":
   root = tk.Tk()
   app = OCRReviewApp(root)
   root.mainloop()
