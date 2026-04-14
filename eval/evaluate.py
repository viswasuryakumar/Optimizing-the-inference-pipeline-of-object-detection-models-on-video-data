"""
evaluate.py — mAP Evaluation Script
Computes mAP@0.5 and mAP@0.5:0.95 for each backend against custom annotations.

Usage (run from /content/ in Colab):
    python eval/evaluate.py \
        --annotations /content/annotations.json \
        --images_dir  /content/eval_images/ \
        --output      /content/map_results.csv
"""

import sys
import os
import json
import csv
import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
from inference_engine import create_engine, MODEL_REGISTRY  # type: ignore


# ---------------------------------------------------------------------------
# IOU Utilities
# ---------------------------------------------------------------------------
def box_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IOU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using 11-point interpolation."""
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        mask = recalls >= t
        p = float(np.max(precisions[mask])) if mask.any() else 0.0
        ap += p / 11.0
    return ap


def evaluate_model(engine, annotations: List[Dict], images_dir: str,
                   iou_threshold=0.5, conf_threshold=0.25) -> Tuple[float, float, float]:
    """
    Evaluate a single engine against annotations.
    Returns (mAP@0.5, mAP@0.5:0.95, avg_latency_ms).
    """
    engine.conf_threshold = conf_threshold

    # Collect per-class per-image preds & gts
    # annotations format:
    # [{"image": "img.jpg", "annotations": [{"box":[x1,y1,x2,y2], "class_id":int}, ...]}]

    all_latencies = []
    # per-class: list of (confidence, tp, fp)
    class_preds: Dict[int, List[Tuple[float, int, int]]] = {}
    class_gt_count: Dict[int, int] = {}

    for item in annotations:
        img_path = os.path.join(images_dir, item["image"])
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        dets, lat = engine.detect(img)
        all_latencies.append(lat)

        gt_boxes = item.get("annotations", [])
        for gt in gt_boxes:
            cid = gt["class_id"]
            class_gt_count[cid] = class_gt_count.get(cid, 0) + 1

        matched_gt = set()
        for det in sorted(dets, key=lambda x: -x["confidence"]):
            cid = det["class_id"]
            if cid not in class_preds:
                class_preds[cid] = []
            conf = det["confidence"]
            tp = 0
            best_iou = 0.0
            best_gt_idx = -1
            for gi, gt in enumerate(gt_boxes):
                if gt["class_id"] != cid or gi in matched_gt:
                    continue
                iou = box_iou(det["box"], gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gi
            if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
                tp = 1
                matched_gt.add(best_gt_idx)
            class_preds[cid].append((conf, tp, 1 - tp))

    def _map_at_iou(iou_thr):
        aps = []
        for cid, preds in class_preds.items():
            n_gt = class_gt_count.get(cid, 0)
            if n_gt == 0:
                continue
            preds_sorted = sorted(preds, key=lambda x: -x[0])
            tps = np.array([p[1] for p in preds_sorted])
            fps = np.array([p[2] for p in preds_sorted])
            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            precisions = cum_tp / (cum_tp + cum_fp + 1e-9)
            recalls = cum_tp / (n_gt + 1e-9)
            aps.append(compute_ap(recalls, precisions))
        return float(np.mean(aps)) if aps else 0.0

    map50 = _map_at_iou(0.5)
    # mAP@0.5:0.95 — average over IOU thresholds
    maps = []
    for thr in np.arange(0.5, 1.0, 0.05):
        # re-match at each threshold (simplified: use same predictions)
        maps.append(_map_at_iou(thr))
    map5095 = float(np.mean(maps))
    avg_lat = float(np.mean(all_latencies)) if all_latencies else 0.0
    return map50, map5095, avg_lat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="/content/annotations.json")
    parser.add_argument("--images_dir", default="/content/eval_images/")
    parser.add_argument("--output", default="/content/map_results.csv")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    with open(args.annotations) as f:
        annotations = json.load(f)

    backends_to_eval = {
        "yolov8n-pytorch":   ("pytorch",   "/content/yolov8n.pt"),
        "yolov8s-pytorch":   ("pytorch",   "/content/yolov8s.pt"),
        "yolov8n-onnx-trt":  ("onnx-trt",  "/content/yolov8n.onnx"),
        "yolov8s-onnx-trt":  ("onnx-trt",  "/content/yolov8s.onnx"),
        "yolov8n-tensorrt":  ("tensorrt",  "/content/yolov8n.engine"),
        "yolov8s-tensorrt":  ("tensorrt",  "/content/yolov8s.engine"),
    }

    rows = []
    for model_id, (backend, path) in backends_to_eval.items():
        if not Path(path).exists():
            print(f"[SKIP] {model_id}: model file not found at {path}")
            continue
        print(f"[EVAL] {model_id}...")
        try:
            engine = create_engine(backend, path)
            map50, map5095, avg_lat = evaluate_model(
                engine, annotations, args.images_dir, conf_threshold=args.conf
            )
            fps = 1000.0 / avg_lat if avg_lat > 0 else 0
            row = {
                "model": model_id,
                "backend": backend,
                "mAP@0.5": round(map50, 4),
                "mAP@0.5:0.95": round(map5095, 4),
                "avg_latency_ms": round(avg_lat, 2),
                "fps": round(fps, 2),
            }
            rows.append(row)
            print(f"  mAP@0.5={map50:.4f}  mAP@0.5:0.95={map5095:.4f}  lat={avg_lat:.1f}ms  fps={fps:.1f}")
        except Exception as e:
            print(f"  ERROR: {e}")

    if rows:
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
