"""
inference_engine.py
Provides three inference backends for YOLOv8 object detection:
  1. PyTorchEngine   — baseline CUDA inference
  2. ONNXTRTEngine   — ONNX Runtime with TensorRT Execution Provider
  3. TensorRTEngine  — native TensorRT .engine file
"""

import time
import abc
import numpy as np
import cv2
from typing import List, Dict, Tuple

# COCO class names (80 classes)
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
    "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
    "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant",
    "bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
    "teddy bear","hair drier","toothbrush"
]

# Color palette (BGR) per class
np.random.seed(42)
CLASS_COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype=np.uint8)


def letterbox(img: np.ndarray, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize image with unchanged aspect ratio using padding."""
    h, w = img.shape[:2]
    nh, nw = new_shape
    scale = min(nw / w, nh / h)
    nw_scaled, nh_scaled = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (nw_scaled, nh_scaled), interpolation=cv2.INTER_LINEAR)
    padded = np.full((nh, nw, 3), color, dtype=np.uint8)
    dw, dh = (nw - nw_scaled) // 2, (nh - nh_scaled) // 2
    padded[dh:dh + nh_scaled, dw:dw + nw_scaled] = img_resized
    return padded, scale, dw, dh


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] to [x1, y1, x2, y2]."""
    b = boxes.copy()
    b[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    b[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    b[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    b[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return b


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold=0.45) -> List[int]:
    """Non-maximum suppression."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


def postprocess(output: np.ndarray, orig_shape: Tuple[int, int],
                scale: float, dw: int, dh: int,
                conf_threshold=0.25, iou_threshold=0.45) -> List[Dict]:
    """
    Convert raw YOLOv8 output to list of detections.
    output shape: [1, 84, 8400]  (84 = 4 box + 80 classes)
    """
    if output.ndim == 3:
        output = output[0]  # -> [84, 8400]
    output = output.T      # -> [8400, 84]

    boxes_raw = output[:, :4]
    class_scores = output[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_ids)), class_ids]

    mask = confidences > conf_threshold
    boxes_raw, confidences, class_ids = boxes_raw[mask], confidences[mask], class_ids[mask]

    if len(boxes_raw) == 0:
        return []

    boxes_xyxy = xywh2xyxy(boxes_raw)
    keep = nms(boxes_xyxy, confidences, iou_threshold)

    H_orig, W_orig = orig_shape
    detections = []
    for idx in keep:
        x1, y1, x2, y2 = boxes_xyxy[idx]
        # Reverse letterbox
        x1 = (x1 - dw) / scale
        y1 = (y1 - dh) / scale
        x2 = (x2 - dw) / scale
        y2 = (y2 - dh) / scale
        # Clamp
        x1, x2 = max(0, x1), min(W_orig, x2)
        y1, y2 = max(0, y1), min(H_orig, y2)
        cid = int(class_ids[idx])
        detections.append({
            "box": [float(x1), float(y1), float(x2), float(y2)],
            "confidence": float(confidences[idx]),
            "class_id": cid,
            "class_name": COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else str(cid)
        })
    return detections


def draw_detections(img: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """Draw bounding boxes and labels on an image."""
    img_out = img.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        cid = det["class_id"]
        color = tuple(int(c) for c in CLASS_COLORS[cid % len(CLASS_COLORS)])
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(img_out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img_out, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(img_out, label, (x1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img_out


# ---------------------------------------------------------------------------
# Abstract Base
# ---------------------------------------------------------------------------
class BaseEngine(abc.ABC):
    def __init__(self, model_name: str, conf_threshold=0.25, iou_threshold=0.45):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = (640, 640)

    def preprocess(self, img_bgr: np.ndarray):
        padded, scale, dw, dh = letterbox(img_bgr, self.input_size)
        blob = padded[:, :, ::-1].astype(np.float32) / 255.0  # BGR→RGB, norm
        blob = blob.transpose(2, 0, 1)[np.newaxis]            # [1,3,H,W]
        return blob, scale, dw, dh

    @abc.abstractmethod
    def _run_inference(self, blob: np.ndarray) -> np.ndarray:
        ...

    def detect(self, img_bgr: np.ndarray) -> Tuple[List[Dict], float]:
        """Returns (detections, latency_ms)."""
        blob, scale, dw, dh = self.preprocess(img_bgr)
        t0 = time.perf_counter()
        raw = self._run_inference(blob)
        latency_ms = (time.perf_counter() - t0) * 1000
        detections = postprocess(raw, img_bgr.shape[:2], scale, dw, dh,
                                  self.conf_threshold, self.iou_threshold)
        return detections, latency_ms


# ---------------------------------------------------------------------------
# 1. PyTorch (CUDA)
# ---------------------------------------------------------------------------
class PyTorchEngine(BaseEngine):
    def __init__(self, weights: str, **kwargs):
        super().__init__(model_name=f"PyTorch:{weights}", **kwargs)
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.model.model.eval()
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.model.to(self.device)

    def _run_inference(self, blob: np.ndarray) -> np.ndarray:
        import torch
        tensor = torch.from_numpy(blob).to(self.device)
        with torch.no_grad():
            preds = self.model.model(tensor)[0]
        return preds.cpu().numpy()


# ---------------------------------------------------------------------------
# 2. ONNX Runtime (TensorRT Execution Provider)
# ---------------------------------------------------------------------------
class ONNXTRTEngine(BaseEngine):
    def __init__(self, onnx_path: str, **kwargs):
        super().__init__(model_name=f"ONNX-TRT:{onnx_path}", **kwargs)
        import onnxruntime as ort
        providers = [
            ("TensorrtExecutionProvider", {
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": "/tmp/trt_cache",
                "trt_fp16_enable": True,
            }),
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def _run_inference(self, blob: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: blob})[0]


# ---------------------------------------------------------------------------
# 3. TensorRT (.engine)
# ---------------------------------------------------------------------------
class TensorRTEngine(BaseEngine):
    def __init__(self, engine_path: str, **kwargs):
        super().__init__(model_name=f"TensorRT:{engine_path}", **kwargs)
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
        self.trt = trt
        self.cuda = cuda

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        # Allocate buffers
        self.inputs, self.outputs, self.bindings, self.stream = self._allocate_buffers()

    def _allocate_buffers(self):
        import tensorrt as trt
        import pycuda.driver as cuda
        import numpy as np
        inputs, outputs, bindings = [], [], []
        stream = cuda.Stream()
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = self.engine.get_tensor_shape(name)
            size = abs(int(np.prod(shape)))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                inputs.append({"host": host_mem, "device": device_mem, "name": name, "shape": shape})
            else:
                outputs.append({"host": host_mem, "device": device_mem, "name": name, "shape": shape})
        return inputs, outputs, bindings, stream

    def _run_inference(self, blob: np.ndarray) -> np.ndarray:
        import pycuda.driver as cuda
        np.copyto(self.inputs[0]["host"], blob.ravel())
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0]["host"], self.outputs[0]["device"], self.stream)
        self.stream.synchronize()
        shape = self.outputs[0]["shape"]
        return self.outputs[0]["host"].reshape(shape)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def create_engine(backend: str, model_path: str, **kwargs) -> BaseEngine:
    backend = backend.lower()
    if backend == "pytorch":
        return PyTorchEngine(model_path, **kwargs)
    elif backend in ("onnx", "onnx-trt", "onnxtrt"):
        return ONNXTRTEngine(model_path, **kwargs)
    elif backend in ("tensorrt", "trt"):
        return TensorRTEngine(model_path, **kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}")
