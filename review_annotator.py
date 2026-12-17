import csv
import shutil
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "processed" / "review_manifest.csv"
LABELS = ROOT / "data" / "processed" / "labels"
STAGING = ROOT / "dataset_staging"
OUT_IMAGES = STAGING / "images"
OUT_LABELS = STAGING / "labels"

OUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUT_LABELS.mkdir(parents=True, exist_ok=True)

CLASSES = {"multimeter": 0, "display": 1}
NAMES = {0: "multimeter", 1: "display"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ReviewAnnotator:
    def __init__(self, root):
        self.root = root
        self.root.title("FieldLens Dataset Review")
        self.root.geometry("1450x900")

        with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))

        self.index = 0
        self.image = None
        self.photo = None
        self.boxes = []
        self.selected_class = tk.StringVar(value="multimeter")
        self.decision = tk.StringVar(value="")
        self.scale = 1.0
        self.ox = 0
        self.oy = 0
        self.start = None

        self.build_ui()

        if self.rows:
            self.load_image()
        else:
            self.status.set("No images in manifest")

    def save_manifest(self):
        fields = [
            "image_id", "sha256", "source_path",
            "duplicate_sources", "annotation_status",
            "review_decision"
        ]
        with MANIFEST.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)

    def build_ui(self):
        bar = tk.Frame(self.root, bg="#222222")
        bar.pack(fill=tk.X)

        tk.Label(
            bar, text="FIELDLENS DATASET REVIEW",
            bg="#222222", fg="white",
            font=("Arial", 15, "bold")
        ).pack(side=tk.LEFT, padx=12, pady=10)

        tk.OptionMenu(
            bar, self.selected_class, "multimeter", "display"
        ).pack(side=tk.LEFT, padx=8)

        tk.Button(bar, text="Previous", command=lambda: self.navigate(-1)).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text="Next", command=lambda: self.navigate(1)).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text="Delete Selected Box", command=self.delete_box).pack(side=tk.LEFT, padx=5)
        tk.Button(bar, text="KEEP", bg="#2E7D32", fg="white", command=self.keep).pack(side=tk.LEFT, padx=5)
        tk.Button(bar, text="REJECT", bg="#B71C1C", fg="white", command=lambda: self.decide("REJECT")).pack(side=tk.LEFT, padx=5)
        tk.Button(bar, text="REVIEW LATER", command=lambda: self.decide("REVIEW_LATER")).pack(side=tk.LEFT, padx=5)

        body = tk.Frame(self.root)
        body.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(body, width=42)
        self.listbox.pack(side=tk.LEFT, fill=tk.Y)
        for row in self.rows:
            name = Path(row["source_path"]).name
            status = row["review_decision"] or row["annotation_status"]
            self.listbox.insert(tk.END, f"{status[:12]:12} {name}")

        self.listbox.bind("<<ListboxSelect>>", self.select_item)

        self.canvas = tk.Canvas(body, bg="#171717", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self.mouse_down)
        self.canvas.bind("<B1-Motion>", self.mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_up)
        self.canvas.bind("<Configure>", lambda e: self.render())

        self.status = tk.StringVar(value="Ready")
        tk.Label(
            self.root, textvariable=self.status,
            anchor="w", bg="#222222", fg="white"
        ).pack(fill=tk.X)

    def current(self):
        return self.rows[self.index]

    def source_path(self):
        return ROOT / self.current()["source_path"]

    def output_label(self):
        return OUT_LABELS / f'{self.current()["image_id"]}.txt'

    def load_existing_labels(self):
        self.boxes = []
        row = self.current()
        candidates = [self.output_label()]

        # Legacy annotations for the 11 previously annotated images.
        if row["annotation_status"] == "ANNOTATED_EXISTING":
            candidates.append(LABELS / f"{self.source_path().stem}.txt")

        label_path = next((p for p in candidates if p.exists()), None)
        if label_path is None:
            return

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                if cls not in NAMES or not all(0 <= v <= 1 for v in (cx, cy, w, h)):
                    continue
                self.boxes.append({
                    "class": cls,
                    "x1": (cx - w / 2) * self.image.width,
                    "y1": (cy - h / 2) * self.image.height,
                    "x2": (cx + w / 2) * self.image.width,
                    "y2": (cy + h / 2) * self.image.height
                })
            except (ValueError, IndexError):
                continue

    def load_image(self):
        path = self.source_path()
        try:
            self.image = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Image error", str(e))
            return

        self.load_existing_labels()
        self.render()

        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(self.index)
        self.listbox.see(self.index)

        row = self.current()
        self.decision.set(row["review_decision"])
        self.status.set(
            f'{self.index + 1}/{len(self.rows)} | '
            f'{path.parent.name}/{path.name} | '
            f'Existing boxes: {len(self.boxes)}'
        )

    def render(self):
        if self.image is None:
            return

        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        iw, ih = self.image.size

        self.scale = min((cw - 30) / iw, (ch - 30) / ih)
        self.ox = (cw - iw * self.scale) / 2
        self.oy = (ch - ih * self.scale) / 2

        resized = self.image.resize((
            max(1, int(iw * self.scale)),
            max(1, int(ih * self.scale))
        ), Image.Resampling.LANCZOS)

        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(self.ox, self.oy, anchor="nw", image=self.photo)

        for i, b in enumerate(self.boxes):
            color = "#00A8FF" if b["class"] == 0 else "#FF4040"
            x1 = self.ox + b["x1"] * self.scale
            y1 = self.oy + b["y1"] * self.scale
            x2 = self.ox + b["x2"] * self.scale
            y2 = self.oy + b["y2"] * self.scale
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3)
            self.canvas.create_text(
                x1 + 5, y1 + 5, anchor="nw",
                text=NAMES[b["class"]], fill=color,
                font=("Arial", 11, "bold")
            )

    def to_image_coords(self, event):
        x = (event.x - self.ox) / self.scale
        y = (event.y - self.oy) / self.scale
        return (
            max(0, min(x, self.image.width)),
            max(0, min(y, self.image.height))
        )

    def mouse_down(self, event):
        x, y = self.to_image_coords(event)
        self.start = (x, y)

    def mouse_move(self, event):
        if self.start is None:
            return
        self.render()
        x, y = self.to_image_coords(event)
        sx, sy = self.start
        self.canvas.create_rectangle(
            self.ox + sx * self.scale,
            self.oy + sy * self.scale,
            self.ox + x * self.scale,
            self.oy + y * self.scale,
            outline="yellow", width=2
        )

    def mouse_up(self, event):
        if self.start is None:
            return
        x, y = self.to_image_coords(event)
        sx, sy = self.start
        self.start = None

        x1, x2 = sorted((sx, x))
        y1, y2 = sorted((sy, y))

        if x2 - x1 < 5 or y2 - y1 < 5:
            return

        self.boxes.append({
            "class": CLASSES[self.selected_class.get()],
            "x1": x1, "y1": y1, "x2": x2, "y2": y2
        })
        self.render()

    def delete_box(self):
        if not self.boxes:
            return
        # Remove the most recently drawn box.
        self.boxes.pop()
        self.render()

    def save_annotation(self):
        if self.image is None:
            return False

        classes = {b["class"] for b in self.boxes}
        if classes != {0, 1}:
            messagebox.showwarning(
                "Incomplete annotation",
                "A KEEP image must have both a multimeter box and a display box."
            )
            return False

        iw, ih = self.image.size
        lines = []

        for b in self.boxes:
            x1, x2 = sorted((b["x1"], b["x2"]))
            y1, y2 = sorted((b["y1"], b["y2"]))
            cx = ((x1 + x2) / 2) / iw
            cy = ((y1 + y2) / 2) / ih
            w = (x2 - x1) / iw
            h = (y2 - y1) / ih
            lines.append(
                f'{b["class"]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}'
            )

        row = self.current()
        destination = OUT_IMAGES / (
            f'{row["image_id"]}{self.source_path().suffix.lower()}'
        )
        self.image.save(destination)
        self.output_label().write_text("\n".join(lines) + "\n", encoding="utf-8")

        row["annotation_status"] = "ANNOTATED"
        return True

    def keep(self):
        if not self.save_annotation():
            return
        self.current()["review_decision"] = "KEEP"
        self.save_manifest()
        self.refresh_list()
        self.status.set("KEEP saved to dataset_staging")
        self.navigate(1, force=True)

    def decide(self, decision):
        self.current()["review_decision"] = decision
        self.save_manifest()
        self.refresh_list()
        self.status.set(f"Decision saved: {decision}")
        self.navigate(1, force=True)

    def refresh_list(self):
        self.listbox.delete(0, tk.END)
        for row in self.rows:
            name = Path(row["source_path"]).name
            status = row["review_decision"] or row["annotation_status"]
            self.listbox.insert(tk.END, f"{status[:12]:12} {name}")

    def navigate(self, step, force=False):
        if not force and self.start is not None:
            return
        new_index = self.index + step
        if 0 <= new_index < len(self.rows):
            self.index = new_index
            self.load_image()

    def select_item(self, event):
        selection = self.listbox.curselection()
        if selection:
            self.index = selection[0]
            self.load_image()


if __name__ == "__main__":
    root = tk.Tk()
    app = ReviewAnnotator(root)
    root.mainloop()
