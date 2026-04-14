"""
main.py — FastAPI Object Detection Backend
OpenAI-compatible endpoint structure:
  POST /v1/detect/image
  POST /v1/detect/video
  GET  /v1/models
  GET  /v1/benchmark
"""

import os
import io
import time
import base64
import tempfile
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# ---- Import inference engines after model export ----
from inference_engine import create_engine, draw_detections, BaseEngine

app = FastAPI(
    title="Object Detection API",
    description="OpenAI-compatible API for YOLO object detection with TensorRT & ONNX acceleration.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global model registry  {name: engine_instance}
# ---------------------------------------------------------------------------
ENGINES: dict[str, BaseEngine] = {}

MODEL_REGISTRY = {
    "yolov8n-pytorch":   ("pytorch",   "/content/yolov8n.pt"),
    "yolov8s-pytorch":   ("pytorch",   "/content/yolov8s.pt"),
    "yolov8n-onnx-trt":  ("onnx-trt",  "/content/yolov8n.onnx"),
    "yolov8s-onnx-trt":  ("onnx-trt",  "/content/yolov8s.onnx"),
    "yolov8n-tensorrt":  ("tensorrt",  "/content/yolov8n.engine"),
    "yolov8s-tensorrt":  ("tensorrt",  "/content/yolov8s.engine"),
}


def get_engine(model_id: str) -> BaseEngine:
    if model_id not in ENGINES:
        if model_id not in MODEL_REGISTRY:
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
        backend, path = MODEL_REGISTRY[model_id]
        if not Path(path).exists():
            raise HTTPException(status_code=503, detail=f"Model file not found: {path}. Run export cells first.")
        ENGINES[model_id] = create_engine(backend, path)
    return ENGINES[model_id]


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class Detection(BaseModel):
    box: List[float]          # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str


class DetectionResponse(BaseModel):
    model: str
    backend: str
    latency_ms: float
    detections: List[Detection]
    annotated_image_b64: Optional[str] = None  # base64 JPEG


class VideoDetectionResponse(BaseModel):
    model: str
    backend: str
    total_frames: int
    processed_frames: int
    avg_latency_ms: float
    fps: float
    per_frame: List[dict]


class ModelInfo(BaseModel):
    id: str
    backend: str
    loaded: bool


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "Object Detection API", "version": "1.0.0"}


@app.get("/v1/models", response_model=List[ModelInfo], tags=["Models"])
def list_models():
    return [
        ModelInfo(id=k, backend=v[0], loaded=(k in ENGINES))
        for k, v in MODEL_REGISTRY.items()
    ]


@app.post("/v1/detect/image", response_model=DetectionResponse, tags=["Detection"])
async def detect_image(
    file: UploadFile = File(...),
    model_id: str = Form("yolov8n-onnx-trt"),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    return_annotated: bool = Form(True),
):
    """Detect objects in an uploaded image."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    engine = get_engine(model_id)
    engine.conf_threshold = conf_threshold
    engine.iou_threshold = iou_threshold

    detections, latency_ms = engine.detect(img)

    annotated_b64 = None
    if return_annotated:
        annotated = draw_detections(img, detections)
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        annotated_b64 = base64.b64encode(buf.tobytes()).decode()

    backend_name = model_id.split("-", 1)[1] if "-" in model_id else model_id
    return DetectionResponse(
        model=model_id,
        backend=backend_name,
        latency_ms=round(latency_ms, 2),
        detections=[Detection(**d) for d in detections],
        annotated_image_b64=annotated_b64,
    )


@app.post("/v1/detect/video", response_model=VideoDetectionResponse, tags=["Detection"])
async def detect_video(
    file: UploadFile = File(...),
    model_id: str = Form("yolov8n-onnx-trt"),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    frame_skip: int = Form(1),
    max_frames: int = Form(300),
):
    """Detect objects in an uploaded video."""
    contents = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file.")

        engine = get_engine(model_id)
        engine.conf_threshold = conf_threshold
        engine.iou_threshold = iou_threshold

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        per_frame = []
        latencies = []
        frame_idx = 0
        processed = 0

        while cap.isOpened() and processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_skip == 0:
                dets, lat = engine.detect(frame)
                latencies.append(lat)
                per_frame.append({
                    "frame": frame_idx,
                    "latency_ms": round(lat, 2),
                    "num_detections": len(dets),
                    "detections": dets,
                })
                processed += 1
            frame_idx += 1

        cap.release()
    finally:
        os.unlink(tmp_path)

    avg_lat = float(np.mean(latencies)) if latencies else 0
    fps = 1000.0 / avg_lat if avg_lat > 0 else 0
    backend_name = model_id.split("-", 1)[1] if "-" in model_id else model_id
    return VideoDetectionResponse(
        model=model_id,
        backend=backend_name,
        total_frames=total_frames,
        processed_frames=processed,
        avg_latency_ms=round(avg_lat, 2),
        fps=round(fps, 2),
        per_frame=per_frame,
    )


@app.get("/v1/benchmark", tags=["Evaluation"])
def benchmark_all(
    image_path: str = "/content/sample.jpg",
    warmup: int = 5,
    runs: int = 50,
):
    """Benchmark all loaded/available models on a sample image."""
    if not Path(image_path).exists():
        raise HTTPException(status_code=400, detail=f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    results = {}

    for model_id, (backend, path) in MODEL_REGISTRY.items():
        if not Path(path).exists():
            results[model_id] = {"error": "model file not found"}
            continue
        try:
            engine = get_engine(model_id)
            # Warmup
            for _ in range(warmup):
                engine.detect(img)
            # Timed runs
            lats = []
            for _ in range(runs):
                _, lat = engine.detect(img)
                lats.append(lat)
            results[model_id] = {
                "backend": backend,
                "avg_latency_ms": round(float(np.mean(lats)), 2),
                "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
                "min_latency_ms": round(float(np.min(lats)), 2),
                "max_latency_ms": round(float(np.max(lats)), 2),
                "fps": round(1000.0 / float(np.mean(lats)), 2),
            }
        except Exception as e:
            results[model_id] = {"error": str(e)}

    return JSONResponse(content=results)
