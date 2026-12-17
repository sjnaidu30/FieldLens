import csv
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data/processed/review_manifest.csv"
PREDICTIONS = ROOT / "data/processed/auto_labels"
OUTPUT = ROOT / "data/processed/reviewed_labels"
REVIEW_LOG = ROOT / "data/processed/reviewed_image_ids.txt"

OUTPUT.mkdir(parents=True, exist_ok=True)

CANVAS_W = 1100
CANVAS_H = 740
COLORS = {0: "#00e676", 1: "#00b0ff"}

with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
    manifest = list(csv.DictReader(f))

images = [
    row for row in manifest
    if row["annotation_status"] == "PENDING"
    and row.get("review_decision", "").strip().upper()
        not in ("REJECT", "REVIEW_LATER")
]

reviewed = set()
if REVIEW_LOG.exists():
    reviewed = set(REVIEW_LOG.read_text(encoding="utf-8").splitlines())

class Reviewer:
    def __init__(self, root):
        self.root = root
        self.index = 0
        self.boxes = []
        self.selected = None
        self.add_mode = None
        self.drag_mode = None
        self.drag_start = None
        self.dirty = False

        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.image_w = 0
        self.image_h = 0
        self.photo = None

        root.title("FieldLens - YOLO Annotation Reviewer")
        root.geometry("1450x950")

        toolbar = tk.Frame(root)
        toolbar.pack(fill="x", padx=8, pady=6)

        tk.Button(toolbar, text="Previous", command=self.previous).pack(side="left", padx=3)
        tk.Button(toolbar, text="Next", command=self.next).pack(side="left", padx=3)
        tk.Button(toolbar, text="Save", command=self.save).pack(side="left", padx=3)
        tk.Button(toolbar, text="Save + Next", command=self.save_next).pack(side="left", padx=3)

        self.add_mm_btn = tk.Button(
            toolbar, text="Add MULTIMETER",
            command=lambda: self.set_add_mode(0), bg="#b9f6ca"
        )
        self.add_mm_btn.pack(side="left", padx=8)

        self.add_display_btn = tk.Button(
            toolbar, text="Add DISPLAY",
            command=lambda: self.set_add_mode(1), bg="#b3e5fc"
        )
        self.add_display_btn.pack(side="left", padx=3)

        tk.Button(
            toolbar, text="Change Class",
            command=self.change_class
        ).pack(side="left", padx=8)

        tk.Button(
            toolbar, text="Delete Selected Box",
            command=self.delete_selected, fg="red"
        ).pack(side="left", padx=3)

        self.status = tk.Label(root, text="", anchor="w")
        self.status.pack(fill="x", padx=10)

        self.canvas = tk.Canvas(
            root, width=CANVAS_W, height=CANVAS_H,
            bg="#202020", cursor="crosshair"
        )
        self.canvas.pack(padx=8, pady=5)

        self.help = tk.Label(
            root,
            text=(
                "Click a box to select it. Drag inside to move. "
                "Drag a corner handle to resize. "
                "Choose Add MULTIMETER or Add DISPLAY, then drag to draw a box."
            ),
            anchor="w"
        )
        self.help.pack(fill="x", padx=10, pady=5)

        self.canvas.bind("<ButtonPress-1>", self.mouse_down)
        self.canvas.bind("<B1-Motion>", self.mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_up)

        self.load_image()

    def current_row(self):
        return images[self.index]

    def image_path(self):
        return ROOT / self.current_row()["source_path"]

    def label_path(self):
        return OUTPUT / f'{self.current_row()["image_id"]}.txt'

    def prediction_path(self):
        return PREDICTIONS / f'{self.current_row()["image_id"]}.txt'

    def load_boxes(self):
        path = self.label_path()
        if not path.exists():
            path = self.prediction_path()

        boxes = []
        if not path.exists():
            return boxes

        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue

            cls, xc, yc, bw, bh = map(float, parts)
            if int(cls) not in (0, 1):
                continue

            x1 = (xc - bw / 2) * self.image_w
            y1 = (yc - bh / 2) * self.image_h
            x2 = (xc + bw / 2) * self.image_w
            y2 = (yc + bh / 2) * self.image_h

            boxes.append({
                "cls": int(cls),
                "x1": max(0, min(self.image_w, x1)),
                "y1": max(0, min(self.image_h, y1)),
                "x2": max(0, min(self.image_w, x2)),
                "y2": max(0, min(self.image_h, y2))
            })

        return boxes

    def load_image(self):
        if not images:
            self.status.config(text="No pending images to review.")
            return

        row = self.current_row()
        path = self.image_path()

        image = cv2.imread(str(path))
        if image is None:
            messagebox.showerror("Image error", f"Cannot open:\n{path}")
            return

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.image_h, self.image_w = image.shape[:2]

        self.scale = min(
            CANVAS_W / self.image_w,
            CANVAS_H / self.image_h
        )
        display_w = int(self.image_w * self.scale)
        display_h = int(self.image_h * self.scale)

        self.offset_x = (CANVAS_W - display_w) // 2
        self.offset_y = (CANVAS_H - display_h) // 2

        resized = cv2.resize(image, (display_w, display_h))
        self.photo = ImageTk.PhotoImage(Image.fromarray(resized))

        self.boxes = self.load_boxes()
        self.selected = None
        self.add_mode = None
        self.drag_mode = None
        self.dirty = False

        self.status.config(
            text=f'{self.index + 1}/{len(images)} | {path.name} | '
                 f'{len(self.boxes)} boxes | '
                 f'{"REVIEWED" if row["image_id"] in reviewed else "NOT REVIEWED"}'
        )
        self.draw()

    def to_image(self, x, y):
        ix = (x - self.offset_x) / self.scale
        iy = (y - self.offset_y) / self.scale
        return (
            max(0, min(self.image_w, ix)),
            max(0, min(self.image_h, iy))
        )

    def to_canvas(self, x, y):
        return (
            self.offset_x + x * self.scale,
            self.offset_y + y * self.scale
        )

    def draw(self):
        self.canvas.delete("all")

        if self.photo:
            self.canvas.create_image(
                self.offset_x, self.offset_y,
                image=self.photo, anchor="nw"
            )

        for i, box in enumerate(self.boxes):
            x1, y1 = self.to_canvas(box["x1"], box["y1"])
            x2, y2 = self.to_canvas(box["x2"], box["y2"])
            color = COLORS[box["cls"]]
            selected = i == self.selected

            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline="#ffffff" if selected else color,
                width=3 if selected else 2
            )

            name = "MULTIMETER" if box["cls"] == 0 else "DISPLAY"
            self.canvas.create_text(
                x1 + 4, max(10, y1 - 10),
                text=name, fill=color,
                anchor="sw", font=("Arial", 11, "bold")
            )

            if selected:
                for hx, hy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                    self.canvas.create_rectangle(
                        hx - 5, hy - 5, hx + 5, hy + 5,
                        fill="white", outline="black"
                    )

        if self.drag_mode == "add" and self.drag_start:
            x1, y1 = self.drag_start
            x2, y2 = self.current_mouse
            color = COLORS[self.add_mode]
            self.canvas.create_rectangle(
                x1, y1, x2, y2, outline=color, width=2
            )

    def set_add_mode(self, cls):
        self.add_mode = cls
        self.selected = None
        self.help.config(
            text="Drag on the image to draw a new "
                 + ("MULTIMETER" if cls == 0 else "DISPLAY") + " box."
        )
        self.draw()

    def mouse_down(self, event):
        x, y = event.x, event.y
        self.current_mouse = (x, y)

        if self.add_mode is not None:
            self.drag_mode = "add"
            self.drag_start = (x, y)
            self.draw()
            return

        ix, iy = self.to_image(x, y)

        if self.selected is not None:
            box = self.boxes[self.selected]
            corners = {
                "tl": (box["x1"], box["y1"]),
                "tr": (box["x2"], box["y1"]),
                "bl": (box["x1"], box["y2"]),
                "br": (box["x2"], box["y2"])
            }

            for mode, (cx, cy) in corners.items():
                px, py = self.to_canvas(cx, cy)
                if abs(x - px) <= 10 and abs(y - py) <= 10:
                    self.drag_mode = mode
                    self.drag_start = (ix, iy)
                    self.draw()
                    return

        self.selected = None

        for i in reversed(range(len(self.boxes))):
            b = self.boxes[i]
            if b["x1"] <= ix <= b["x2"] and b["y1"] <= iy <= b["y2"]:
                self.selected = i
                self.drag_mode = "move"
                self.drag_start = (ix, iy)
                break

        self.draw()

    def mouse_move(self, event):
        if self.drag_mode is None or self.drag_start is None:
            return

        self.current_mouse = (event.x, event.y)

        if self.drag_mode == "add":
            self.draw()
            return

        ix, iy = self.to_image(event.x, event.y)
        sx, sy = self.drag_start
        dx, dy = ix - sx, iy - sy

        box = self.boxes[self.selected]

        if self.drag_mode == "move":
            box["x1"] += dx
            box["x2"] += dx
            box["y1"] += dy
            box["y2"] += dy
        else:
            if "l" in self.drag_mode:
                box["x1"] = ix
            if "r" in self.drag_mode:
                box["x2"] = ix
            if "t" in self.drag_mode:
                box["y1"] = iy
            if "b" in self.drag_mode:
                box["y2"] = iy

        box["x1"] = max(0, min(self.image_w, box["x1"]))
        box["x2"] = max(0, min(self.image_w, box["x2"]))
        box["y1"] = max(0, min(self.image_h, box["y1"]))
        box["y2"] = max(0, min(self.image_h, box["y2"]))

        self.drag_start = (ix, iy)
        self.dirty = True
        self.draw()

    def mouse_up(self, event):
        if self.drag_mode == "add" and self.drag_start:
            x1, y1 = self.to_image(*self.drag_start)
            x2, y2 = self.to_image(event.x, event.y)

            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))

            if right - left >= 5 and bottom - top >= 5:
                self.boxes.append({
                    "cls": self.add_mode,
                    "x1": left, "y1": top,
                    "x2": right, "y2": bottom
                })
                self.selected = len(self.boxes) - 1
                self.dirty = True

            self.add_mode = None

        self.drag_mode = None
        self.drag_start = None
        self.draw()

    def delete_selected(self):
        if self.selected is None:
            messagebox.showinfo("Select box", "Select a box first.")
            return

        del self.boxes[self.selected]
        self.selected = None
        self.dirty = True
        self.draw()

    def change_class(self):
        if self.selected is None:
            messagebox.showinfo("Select box", "Select a box first.")
            return

        box = self.boxes[self.selected]
        box["cls"] = 1 - box["cls"]
        self.dirty = True
        self.draw()

    def save(self):
        if not images:
            return

        lines = []
        for b in self.boxes:
            x1, x2 = sorted((b["x1"], b["x2"]))
            y1, y2 = sorted((b["y1"], b["y2"]))

            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            xc = ((x1 + x2) / 2) / self.image_w
            yc = ((y1 + y2) / 2) / self.image_h
            w = (x2 - x1) / self.image_w
            h = (y2 - y1) / self.image_h

            lines.append(
                f'{b["cls"]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}'
            )

        self.label_path().write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8"
        )

        image_id = self.current_row()["image_id"]
        reviewed.add(image_id)
        REVIEW_LOG.write_text(
            "\n".join(sorted(reviewed)) + "\n",
            encoding="utf-8"
        )

        self.dirty = False
        self.status.config(
            text=self.status.cget("text").replace("NOT REVIEWED", "REVIEWED")
        )
        messagebox.showinfo(
            "Saved",
            f"Corrected labels saved:\n{self.label_path()}"
        )

    def confirm_navigation(self):
        if self.dirty:
            return messagebox.askyesno(
                "Unsaved changes",
                "You have unsaved edits. Discard them and continue?"
            )
        return True

    def next(self):
        if not self.confirm_navigation():
            return
        if self.index < len(images) - 1:
            self.index += 1
            self.load_image()

    def previous(self):
        if not self.confirm_navigation():
            return
        if self.index > 0:
            self.index -= 1
            self.load_image()

    def save_next(self):
        self.save()
        self.next()

root = tk.Tk()
app = Reviewer(root)
root.mainloop()
