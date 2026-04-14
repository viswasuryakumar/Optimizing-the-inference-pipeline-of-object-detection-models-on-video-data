"""
annotate.py — Interactive Annotation Tool
A minimal OpenCV-based tool to annotate bounding boxes in images.
Annotations are saved as JSON for mAP evaluation.

Usage:
    python eval/annotate.py --images_dir /content/eval_images --output /content/annotations.json

Controls:
    Left-click + drag : Draw bounding box
    Enter          : Confirm box, choose class
    R              : Redo / reset current box
    S              : Save and next image
    Q              : Quit and save all
"""

import cv2
import json
import os
import argparse
from pathlib import Path
from inference_engine import COCO_CLASSES


class Annotator:
    def __init__(self, images_dir: str, output_path: str):
        self.images_dir = Path(images_dir)
        self.output_path = output_path
        self.annotations = []
        self.current_box = None
        self.drawing = False
        self.start = (0, 0)
        self.img_orig = None
        self.img_display = None
        self.confirmed_boxes = []

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.current_box = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.img_display = self.img_orig.copy()
            cv2.rectangle(self.img_display, self.start, (x, y), (0, 255, 0), 2)
            for box, cname in self.confirmed_boxes:
                cv2.rectangle(self.img_display, (int(box[0]), int(box[1])),
                              (int(box[2]), int(box[3])), (255, 0, 0), 2)
                cv2.putText(self.img_display, cname, (int(box[0]), int(box[1]) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.current_box = [
                min(self.start[0], x), min(self.start[1], y),
                max(self.start[0], x), max(self.start[1], y)
            ]

    def run(self):
        image_files = sorted([
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])
        if not image_files:
            print("No images found.")
            return

        cv2.namedWindow("Annotator", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Annotator", self.mouse_callback)

        for img_path in image_files:
            self.img_orig = cv2.imread(str(img_path))
            if self.img_orig is None:
                continue
            self.img_display = self.img_orig.copy()
            self.confirmed_boxes = []
            print(f"\nAnnotating: {img_path.name}")
            print("Draw box → Enter (confirm) → type class name → S (save & next) | R (reset) | Q (quit)")

            while True:
                cv2.imshow("Annotator", self.img_display)
                key = cv2.waitKey(30) & 0xFF

                if key == ord('r'):
                    self.current_box = None
                    self.img_display = self.img_orig.copy()
                    for box, cname in self.confirmed_boxes:
                        cv2.rectangle(self.img_display, (int(box[0]), int(box[1])),
                                      (int(box[2]), int(box[3])), (255, 0, 0), 2)
                        cv2.putText(self.img_display, cname, (int(box[0]), int(box[1]) - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                elif key == 13 and self.current_box:  # Enter
                    class_name = input(f"  Class for box {self.current_box} (e.g. person, car): ").strip()
                    if class_name in COCO_CLASSES:
                        cid = COCO_CLASSES.index(class_name)
                        self.confirmed_boxes.append((self.current_box, class_name))
                        cv2.rectangle(self.img_display, (int(self.current_box[0]), int(self.current_box[1])),
                                      (int(self.current_box[2]), int(self.current_box[3])), (255, 0, 0), 2)
                        cv2.putText(self.img_display, class_name,
                                    (int(self.current_box[0]), int(self.current_box[1]) - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                        self.current_box = None
                        print(f"  ✓ Added: {class_name}")
                    else:
                        print(f"  Unknown class '{class_name}'. Valid: {COCO_CLASSES}")
                elif key == ord('s'):
                    ann_list = [
                        {"box": box, "class_id": COCO_CLASSES.index(cname), "class_name": cname}
                        for box, cname in self.confirmed_boxes
                    ]
                    self.annotations.append({"image": img_path.name, "annotations": ann_list})
                    print(f"  Saved {len(ann_list)} annotations for {img_path.name}")
                    break
                elif key == ord('q'):
                    self._save()
                    cv2.destroyAllWindows()
                    return

        self._save()
        cv2.destroyAllWindows()

    def _save(self):
        with open(self.output_path, "w") as f:
            json.dump(self.annotations, f, indent=2)
        print(f"\nAnnotations saved to {self.output_path} ({len(self.annotations)} images)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", default="/content/eval_images")
    parser.add_argument("--output", default="/content/annotations.json")
    args = parser.parse_args()
    Annotator(args.images_dir, args.output).run()
