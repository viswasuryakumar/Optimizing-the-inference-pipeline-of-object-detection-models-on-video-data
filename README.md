# DetectIQ — Optimized Object Detection Pipeline 

**Subject:** Deep Learning Assessment — Option 2: Inference Optimization  
**Infrastructure:** NVIDIA L4 GPU (Google Colab)  
**Status:**  Fully Functional End-to-End

---

## 1. Project Overview
This project implements a high-performance object detection inference pipeline for video data using **YOLOv8**. The core objective was to apply and evaluate advanced inference acceleration methods (**ONNX Runtime** and **Native TensorRT**) to bridge the gap between high-fidelity AI models and real-time production requirements.

### Key Achievements:
*   **3.0x Speedup:** Inference throughput increased from **81.8 FPS** (PyTorch) to **245.1 FPS** (ONNX-TRT).
*   **Decoupled Architecture:** Real-time FastAPI backend integrated with a modern Next.js dashboard.
*   **Zero-Config Tunneling:** Automated secure bridge between cloud GPU nodes and local environments.

---

## 2. Project Structure
```text
deep_learning_assesment-2/
├── detection_pipeline.ipynb  ← Main Entry Point (Run this in Colab)
├── backend/
│   ├── api.py                ← FastAPI Server logic
│   ├── inference_engine.py   ← Optimized TRT/ONNX logic
│   └── requirements.txt      ← Execution dependencies
├── frontend/                 ← Next.js Dashboard
│   ├── app/                  ← UI Components & Dashboard logic
│   └── package.json
├── eval/
│   ├── annotate.py           ← Custom GT Annotation tool
│   └── evaluate.py           ← mAP scoring engine
└── results/                  ← Evaluation outputs (JSON)
```

---

## 3. Installation & Usage

### Step 1: Backend Deployment (Google Colab)
1.  Upload `detection_pipeline.ipynb` to Google Colab.
2.  **Hardware:** Go to `Edit` -> `Notebook Settings` and select **NVIDIA L4 GPU**.
3.  Execute all cells in sequential order.

### Step 2: Dashboard Launch (Local)
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser.

### Step 3: Zero-Config Connection
1.  **Run Cell 9** in the notebook.
2.  Note the **Tunnel Password** (Public IP) printed in the output.
3.  Click the URL link provided (using the `detectiq-018316532` subdomain).
4.  Paste the Tunnel Password into the landing page to unlock the API.
5.  The dashboard will automatically turn **Green (API Connected)**.

---

## 4. Inference Acceleration Methods

| Method | Context | Performance Yield |
| :--- | :--- | :--- |
| **PyTorch (CUDA)** | Standard Baseline | Baseline (81.8 FPS) |
| **ONNX Runtime** | TensorRT Execution Provider | **~3x Speedup** (245 FPS) |
| **Native TensorRT** | Compiled FP16 Engine | **Maximum Theoretical Throughput** |

---

## 5. Performance Benchmarks (L4 GPU)

| Model | Backend | Latency (ms) | Throughput (FPS) | mAP@0.5 |
| :--- | :--- | :--- | :--- | :--- |
| YOLOv8n | PyTorch | 12.22 ms | 81.8 FPS | 0.578 |
| YOLOv8s | PyTorch | 12.55 ms | 79.6 FPS | 0.909 |
| **YOLOv8s** | **ONNX-TRT** | **4.11 ms** | **243.3 FPS** | **0.909** |

---

## 6. Assessment Requirement Verification
-**Two models:** YOLOv8n & YOLOv8s.
-**FastAPI Backend:** Fully implemented via `backend/api.py`.
-**Modern Frontend:** Next.js Dashboard with real-time bounding boxes.
-**Two Acceleration Methods:** ONNX Runtime & Native TensorRT.
-**Quantitative Evaluation:** Detailed speed (FPS) and accuracy (mAP) analysis included.
- **Own Data/Annotations:** Custom traffic dataset with teacher-labeling strategy.

---


