
import csv
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import cv2
from PIL import Image, ImageTk


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MANIFEST = ROOT / "data/processed/review_manifest.csv"
PREDICTIONS = ROOT / "data/processed/auto_labels"
OUTPUT = ROOT / "data/processed/reviewed_labels"
REVIEW_LOG = ROOT / "data/processed/reviewed_image_ids.txt"

OUTPUT.mkdir(parents=True, exist_ok=True)

CANVAS_W = 1100
CANVAS_H = 740

COLORS = {
    0: "#00e676",
    1: "#00b0ff"
}

CLASS_NAMES = {
    0: "MULTIMETER",
    1: "DISPLAY"
}


# ============================================================
# MANIFEST
# ============================================================

with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
    manifest = list(csv.DictReader(f))


def write_manifest():
    if not manifest:
        return

    temp = MANIFEST.with_suffix(".csv.tmp")

    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(manifest[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest)

    temp.replace(MANIFEST)


# ============================================================
# REVIEW LOG
# ============================================================

reviewed = set()

if REVIEW_LOG.exists():
    reviewed = set(
        REVIEW_LOG.read_text(encoding="utf-8").splitlines()
    )


def write_review_log():
    REVIEW_LOG.write_text(
        "\n".join(sorted(reviewed)) + ("\n" if reviewed else ""),
        encoding="utf-8"
    )


# ============================================================
# PENDING IMAGES
# ============================================================

images = [
    row for row in manifest
    if row["annotation_status"].strip().upper() == "PENDING"
    and row.get("review_decision", "").strip().upper()
    not in ("REJECT", "REVIEW_LATER")
]


# ============================================================
# REVIEWER
# ============================================================

class Reviewer:

    def __init__(self, root):

        self.root = root

        # Resume from the first image not yet saved.
        self.index = next(
            (
                i for i, row in enumerate(images)
                if row["image_id"] not in reviewed
            ),
            max(0, len(images) - 1)
        ) if images else 0

        self.boxes = []
        self.selected = None

        self.add_mode = None
        self.drag_mode = None
        self.drag_start = None
        self.current_mouse = (0, 0)

        self.dirty = False

        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.image_w = 0
        self.image_h = 0

        self.photo = None

        root.title("FieldLens - YOLO Annotation Reviewer")
        root.geometry("1450x950")

        # ----------------------------------------------------
        # TOOLBAR
        # ----------------------------------------------------

        toolbar = tk.Frame(root)
        toolbar.pack(fill="x", padx=8, pady=6)

        tk.Button(
            toolbar,
            text="Previous",
            command=self.previous
        ).pack(side="left", padx=3)

        tk.Button(
            toolbar,
            text="Next",
            command=self.next
        ).pack(side="left", padx=3)

        tk.Button(
            toolbar,
            text="Save",
            command=self.save
        ).pack(side="left", padx=3)

        tk.Button(
            toolbar,
            text="Save + Next",
            command=self.save_next
        ).pack(side="left", padx=3)

        tk.Button(
            toolbar,
            text="Reject Image",
            command=self.reject_image,
            fg="red"
        ).pack(side="left", padx=8)

        self.add_mm_btn = tk.Button(
            toolbar,
            text="Add MULTIMETER",
            command=lambda: self.set_add_mode(0),
            bg="#b9f6ca"
        )
        self.add_mm_btn.pack(side="left", padx=8)

        self.add_display_btn = tk.Button(
            toolbar,
            text="Add DISPLAY",
            command=lambda: self.set_add_mode(1),
            bg="#b3e5fc"
        )
        self.add_display_btn.pack(side="left", padx=3)

        tk.Button(
            toolbar,
            text="Change Class",
            command=self.change_class
        ).pack(side="left", padx=8)

        tk.Button(
            toolbar,
            text="Delete Selected Box",
            command=self.delete_selected,
            fg="red"
        ).pack(side="left", padx=3)

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        self.status = tk.Label(
            root,
            text="",
            anchor="w"
        )
        self.status.pack(fill="x", padx=10)

        # ----------------------------------------------------
        # IMAGE CANVAS
        # ----------------------------------------------------

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_W,
            height=CANVAS_H,
            bg="#202020",
            cursor="crosshair"
        )

        self.canvas.pack(padx=8, pady=5)

        self.help = tk.Label(
            root,
            text=(
                "Click a box to select it. "
                "Drag inside to move. "
                "Drag a corner to resize. "
                "Choose an Add button and drag to draw."
            ),
            anchor="w"
        )

        self.help.pack(fill="x", padx=10, pady=5)

        self.canvas.bind(
            "<ButtonPress-1>",
            self.mouse_down
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.mouse_move
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.mouse_up
        )

        self.load_image()

    # ========================================================
    # CURRENT IMAGE
    # ========================================================

    def current_row(self):
        return images[self.index]

    def image_path(self):
        source = self.current_row()["source_path"]
        return ROOT / source

    def label_path(self):
        return OUTPUT / f'{self.current_row()["image_id"]}.txt'

    def prediction_path(self):
        return PREDICTIONS / f'{self.current_row()["image_id"]}.txt'

    # ========================================================
    # LOAD YOLO BOXES
    # ========================================================

    def load_boxes(self):

        path = self.label_path()

        # Prefer manually reviewed labels.
        if not path.exists():
            path = self.prediction_path()

        boxes = []

        if not path.exists():
            return boxes

        for line in path.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                cls, xc, yc, bw, bh = map(float, parts)
            except ValueError:
                continue

            if cls not in (0, 1):
                continue

            if not all(
                0 <= value <= 1
                for value in (xc, yc, bw, bh)
            ):
                continue

            if bw <= 0 or bh <= 0:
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

    # ========================================================
    # LOAD IMAGE
    # ========================================================

    def load_image(self):

        if not images:
            self.status.config(
                text="No pending images to review."
            )
            self.canvas.delete("all")
            return

        row = self.current_row()
        path = self.image_path()

        image = cv2.imread(str(path))

        if image is None:
            messagebox.showerror(
                "Image error",
                f"Cannot open:\n{path}"
            )
            return

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        self.image_h, self.image_w = image.shape[:2]

        self.scale = min(
            CANVAS_W / self.image_w,
            CANVAS_H / self.image_h
        )

        display_w = int(self.image_w * self.scale)
        display_h = int(self.image_h * self.scale)

        self.offset_x = (CANVAS_W - display_w) // 2
        self.offset_y = (CANVAS_H - display_h) // 2

        resized = cv2.resize(
            image,
            (display_w, display_h)
        )

        self.photo = ImageTk.PhotoImage(
            Image.fromarray(resized)
        )

        self.boxes = self.load_boxes()

        self.selected = None
        self.add_mode = None
        self.drag_mode = None
        self.drag_start = None
        self.dirty = False

        self.status.config(
            text=(
                f'{self.index + 1}/{len(images)} | '
                f'{path.name} | '
                f'{len(self.boxes)} boxes | '
                f'{"SAVED" if row["image_id"] in reviewed else "PENDING"}'
            )
        )

        self.draw()

    # ========================================================
    # COORDINATE CONVERSION
    # ========================================================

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

    # ========================================================
    # DRAW BOXES
    # ========================================================

    def draw(self):

        self.canvas.delete("all")

        if self.photo:
            self.canvas.create_image(
                self.offset_x,
                self.offset_y,
                image=self.photo,
                anchor="nw"
            )

        for i, box in enumerate(self.boxes):

            x1, y1 = self.to_canvas(
                box["x1"], box["y1"]
            )

            x2, y2 = self.to_canvas(
                box["x2"], box["y2"]
            )

            color = COLORS[box["cls"]]
            selected = i == self.selected

            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline="#ffffff" if selected else color,
                width=3 if selected else 2
            )

            self.canvas.create_text(
                x1 + 4,
                max(10, y1 - 10),
                text=CLASS_NAMES[box["cls"]],
                fill=color,
                anchor="sw",
                font=("Arial", 11, "bold")
            )

            if selected:

                for hx, hy in [
                    (x1, y1),
                    (x2, y1),
                    (x1, y2),
                    (x2, y2)
                ]:

                    self.canvas.create_rectangle(
                        hx - 5,
                        hy - 5,
                        hx + 5,
                        hy + 5,
                        fill="white",
                        outline="black"
                    )

        if (
            self.drag_mode == "add"
            and self.drag_start
        ):

            x1, y1 = self.drag_start
            x2, y2 = self.current_mouse

            color = COLORS[self.add_mode]

            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline=color,
                width=2
            )

    # ========================================================
    # ADD BOX MODE
    # ========================================================

    def set_add_mode(self, cls):

        self.add_mode = cls
        self.selected = None

        self.help.config(
            text=(
                "Drag on the image to draw a new "
                + CLASS_NAMES[cls]
                + " box."
            )
        )

        self.draw()

    # ========================================================
    # MOUSE DOWN
    # ========================================================

    def mouse_down(self, event):

        x, y = event.x, event.y

        self.current_mouse = (x, y)

        if self.add_mode is not None:

            self.drag_mode = "add"
            self.drag_start = (x, y)

            self.draw()
            return

        ix, iy = self.to_image(x, y)

        # Check resize handles first.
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

                if (
                    abs(x - px) <= 10
                    and abs(y - py) <= 10
                ):

                    self.drag_mode = mode
                    self.drag_start = (ix, iy)

                    self.draw()
                    return

        # Otherwise select a box.
        self.selected = None

        for i in reversed(range(len(self.boxes))):

            b = self.boxes[i]

            if (
                b["x1"] <= ix <= b["x2"]
                and b["y1"] <= iy <= b["y2"]
            ):

                self.selected = i
                self.drag_mode = "move"
                self.drag_start = (ix, iy)

                break

        self.draw()

    # ========================================================
    # MOUSE MOVE
    # ========================================================

    def mouse_move(self, event):

        if (
            self.drag_mode is None
            or self.drag_start is None
        ):
            return

        self.current_mouse = (event.x, event.y)

        if self.drag_mode == "add":
            self.draw()
            return

        ix, iy = self.to_image(
            event.x,
            event.y
        )

        sx, sy = self.drag_start

        dx = ix - sx
        dy = iy - sy

        box = self.boxes[self.selected]

        if self.drag_mode == "move":

            width = box["x2"] - box["x1"]
            height = box["y2"] - box["y1"]

            new_x1 = max(
                0,
                min(self.image_w - width, box["x1"] + dx)
            )

            new_y1 = max(
                0,
                min(self.image_h - height, box["y1"] + dy)
            )

            box["x1"] = new_x1
            box["x2"] = new_x1 + width

            box["y1"] = new_y1
            box["y2"] = new_y1 + height

        else:

            if "l" in self.drag_mode:
                box["x1"] = ix

            if "r" in self.drag_mode:
                box["x2"] = ix

            if "t" in self.drag_mode:
                box["y1"] = iy

            if "b" in self.drag_mode:
                box["y2"] = iy

            box["x1"] = max(
                0, min(self.image_w, box["x1"])
            )

            box["x2"] = max(
                0, min(self.image_w, box["x2"])
            )

            box["y1"] = max(
                0, min(self.image_h, box["y1"])
            )

            box["y2"] = max(
                0, min(self.image_h, box["y2"])
            )

        self.drag_start = (ix, iy)

        self.dirty = True
        self.draw()

    # ========================================================
    # MOUSE RELEASE
    # ========================================================

    def mouse_up(self, event):

        if (
            self.drag_mode == "add"
            and self.drag_start
        ):

            x1, y1 = self.to_image(
                *self.drag_start
            )

            x2, y2 = self.to_image(
                event.x,
                event.y
            )

            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))

            if (
                right - left >= 5
                and bottom - top >= 5
            ):

                self.boxes.append({
                    "cls": self.add_mode,
                    "x1": left,
                    "y1": top,
                    "x2": right,
                    "y2": bottom
                })

                self.selected = len(self.boxes) - 1
                self.dirty = True

            self.add_mode = None

        self.drag_mode = None
        self.drag_start = None

        self.draw()

    # ========================================================
    # DELETE BOX
    # ========================================================

    def delete_selected(self):

        if self.selected is None:

            messagebox.showinfo(
                "Select box",
                "Select a box first."
            )
            return

        del self.boxes[self.selected]

        self.selected = None
        self.dirty = True

        self.draw()

    # ========================================================
    # CHANGE CLASS
    # ========================================================

    def change_class(self):

        if self.selected is None:

            messagebox.showinfo(
                "Select box",
                "Select a box first."
            )
            return

        box = self.boxes[self.selected]

        box["cls"] = 1 - box["cls"]

        self.dirty = True

        self.draw()

    # ========================================================
    # SAVE ANNOTATION
    # ========================================================

    def save(self):

        if not images:
            return False

        classes_present = {
            box["cls"] for box in self.boxes
        }

        if 0 not in classes_present:

            messagebox.showwarning(
                "Missing multimeter",
                "Add or correct the MULTIMETER bounding box before saving."
            )
            return False

        if 1 not in classes_present:

            messagebox.showwarning(
                "Missing display",
                "Add or correct the DISPLAY bounding box before saving."
            )
            return False

        lines = []

        for box in self.boxes:

            x1, x2 = sorted(
                (box["x1"], box["x2"])
            )

            y1, y2 = sorted(
                (box["y1"], box["y2"])
            )

            if (
                x2 - x1 < 2
                or y2 - y1 < 2
            ):
                continue

            xc = ((x1 + x2) / 2) / self.image_w
            yc = ((y1 + y2) / 2) / self.image_h

            w = (x2 - x1) / self.image_w
            h = (y2 - y1) / self.image_h

            lines.append(
                f'{box["cls"]} '
                f'{xc:.6f} {yc:.6f} '
                f'{w:.6f} {h:.6f}'
            )

        image_id = self.current_row()["image_id"]
        label_path = self.label_path()

        # Write safely through a temporary file.
        temp = label_path.with_suffix(".txt.tmp")

        temp.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8"
        )

        temp.replace(label_path)

        # Update manifest.
        row = self.current_row()

        row["annotation_status"] = "ANNOTATED"
        row["review_decision"] = "KEEP"

        write_manifest()

        # Update review log.
        reviewed.add(image_id)
        write_review_log()

        self.dirty = False

        self.status.config(
            text=(
                self.status.cget("text")
                .replace("PENDING", "SAVED")
            )
        )

        messagebox.showinfo(
            "Saved",
            f"Annotation saved successfully:\n{label_path}"
        )

        return True

    # ========================================================
    # REJECT IMAGE
    # ========================================================

    def reject_image(self):

        if not images:
            return

        if self.dirty:

            discard = messagebox.askyesno(
                "Unsaved changes",
                "Discard unsaved edits and reject this image?"
            )

            if not discard:
                return

        confirm = messagebox.askyesno(
            "Reject image",
            (
                "Mark this image as REJECT?\n\n"
                "The original image will NOT be deleted."
            )
        )

        if not confirm:
            return

        row = self.current_row()
        image_id = row["image_id"]

        # Update manifest.
        row["review_decision"] = "REJECT"
        row["annotation_status"] = "PENDING"

        write_manifest()

        # Remove only the corrected annotation.
        # Original image and prediction remain untouched.
        corrected_label = OUTPUT / f"{image_id}.txt"

        if corrected_label.exists():
            corrected_label.unlink()

        # Remove from reviewed log if present.
        reviewed.discard(image_id)
        write_review_log()

        old_index = self.index

        # Refresh pending image list.
        images[:] = [
            item for item in manifest
            if item["annotation_status"].strip().upper() == "PENDING"
            and item.get("review_decision", "").strip().upper()
            not in ("REJECT", "REVIEW_LATER")
        ]

        self.dirty = False
        self.selected = None

        if images:

            self.index = min(
                old_index,
                len(images) - 1
            )

            self.load_image()

        else:

            self.canvas.delete("all")

            self.status.config(
                text="No pending images left to review."
            )

    # ========================================================
    # NAVIGATION
    # ========================================================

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

        if self.save():
            self.next()


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = Reviewer(root)

    root.mainloop()
