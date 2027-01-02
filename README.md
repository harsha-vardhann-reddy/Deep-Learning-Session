# 🧠 Deep Learning and Applications

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?style=flat-square)](https://docs.ultralytics.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![NVIDIA Triton & TensorRT](https://img.shields.io/badge/NVIDIA-Triton%20%26%20TensorRT-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/triton-inference-server)

A structured collection of 12 weekly hands-on lab sessions for **Deep Learning with Accelerated Computing (DLAC)**. This repository documents the complete engineering journey from baseline object detection and traffic scene analytics to GPU inference profiling, model export, and parity validation with ONNX Runtime.

---

## 📌 Overview

Across Week 01 through Week 12, the notebooks and supporting assets cover:

- **VisionPort Object Detection & Serving** — YOLOv8n baseline detection, FastAPI inference gateway, NVIDIA Triton ensemble pipelines, TensorRT FP16/INT8 optimization, and Prometheus monitoring.
- **Dataset Auditing & Preprocessing** — Exploring MS COCO JSON annotations for Indian traffic scenes, bounding-box transformations, scale distributions, and YOLO dataset export.
- **Baseline Detector Evaluation** — End-to-end YOLOv8n evaluation against COCO ground truth with accompanying presentation slides.
- **GPU Acceleration & Benchmarking** — Profiling the CPU-to-GPU inference execution path, measuring latency percentiles, throughput, accuracy, and VRAM utilization.
- **Model Export & Runtime Parity** — Exporting custom PyTorch CNNs and pretrained ResNet-18 / YOLO models to ONNX, validating graphs, testing dynamic batching, and verifying PyTorch vs. ONNX Runtime numerical parity and speedup.

---

## 📚 Table of Contents

| Week | Location | Notebook | Focus Area | Additional Resources |
| :---: | :--- | :--- | :--- | :--- |
| 01 | Root | [Week_01_DLAC.ipynb](./Week_01_DLAC.ipynb) | VisionPort initialization with YOLOv8n, image inference, class distribution & quality audit, request tracing, and FastAPI endpoint prototyping | — |
| 02 | [Week-02/](./Week-02/) | [Week_2_DLAC.ipynb](./Week-02/Week_2_DLAC.ipynb) | VisionPort Triton & TensorRT FP16 simulation, concurrency benchmarking, FastAPI test client, and traffic detection visualizer | [VisionPort README](./Week-02/README.md), [ARCHITECTURE.md](./Week-02/ARCHITECTURE.md), Docker/Triton configs, API gateway, scripts, tests, and output images |
| 03 | Root | [Week_03_DLAC.ipynb](./Week_03_DLAC.ipynb) | End-to-end VisionPort API pipeline: preprocessing, Triton client inference, traffic classification, latency waterfall, and response payload schema | — |
| 04 | Root | [Week_04_DLAC.ipynb](./Week_04_DLAC.ipynb) | Repository verification, PyTorch FP32 vs. FP16 latency and VRAM benchmarking, and ISO 6346 schema unit testing | — |
| 05 | Root | [Week_05_DLAC.ipynb](./Week_05_DLAC.ipynb) | COCO dataset exploration for Indian traffic scenes: JSON structure, bounding-box geometry transforms, ground-truth visualization, and class audit | — |
| 06 | Root | [Week_06_DLAC.ipynb](./Week_06_DLAC.ipynb) | COCO `val2017` traffic-subset EDA: class co-occurrence, scale thresholds (small/medium/large), YOLO label export, and preprocessing summary | — |
| 07 | [Week-07/](./Week-07/) | [Week_7_DLAC.ipynb](./Week-07/Week_7_DLAC.ipynb) | Standalone baseline YOLOv8n detector evaluation on COCO traffic images with ground-truth comparison and metrics export | [Week 07 README](./Week-07/README.md), [DLAC_Week7_Baseline_Detector.pptx](./Week-07/DLAC_Week7_Baseline_Detector.pptx) |
| 08 | Root | [Week_08_DLAC.ipynb](./Week_08_DLAC.ipynb) | GPU inference execution path profiling (data loading, preprocessing, H2D transfer, model forward pass, D2H output) | — |
| 09 | Root | [Week_09_DLAC.ipynb](./Week_09_DLAC.ipynb) | Inference baseline metrics: accuracy, classification mAP, single-image latency, batched throughput, and GPU memory tracking | — |
| 10 | Root | [Week_10_DLAC.ipynb](./Week_10_DLAC.ipynb) | Pretrained YOLOv8 inference, ONNX export and graph validation, ONNX Runtime session execution, and PyTorch vs. ONNX output comparison | — |
| 11 | Root | [Week_11_DLAC.ipynb](./Week_11_DLAC.ipynb) | Custom PyTorch CNN export to ONNX, graph inspection, dynamic batch validation, numerical parity check, and latency/throughput plots | — |
| 12 | Root | [Week_12_DLAC.ipynb](./Week_12_DLAC.ipynb) | Pretrained ResNet-18 export to ONNX, top-1 agreement and prediction parity analysis, latency/speedup benchmarking, and CSV results export | — |

---

## 🗂️ Repository Structure

```text
Deep-Learning-Session/
├── README.md
├── .gitignore
├── Week_01_DLAC.ipynb
├── Week-02/
│   ├── Week_2_DLAC.ipynb
│   ├── README.md
│   ├── ARCHITECTURE.md
│   ├── Dashboard.png
│   ├── Implementation.png
│   ├── Dockerfile.gateway
│   ├── docker-compose.yml
│   ├── requirements.txt
│   ├── .gitignore
│   ├── model_repository/
│   │   ├── container_detector/
│   │   │   ├── 1/model.plan
│   │   │   └── config.pbtxt
│   │   ├── container_ocr/
│   │   │   ├── 1/model.plan
│   │   │   └── config.pbtxt
│   │   └── visionport_pipeline/
│   │       └── config.pbtxt
│   ├── monitoring/
│   │   └── prometheus.yml
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── benchmark_triton.py
│   │   └── build_tensorrt_engine.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── api_gateway/
│   │       ├── __init__.py
│   │       ├── cuda_shm_client.py
│   │       ├── main.py
│   │       ├── schemas.py
│   │       └── triton_client.py
│   ├── tests/
│   │   ├── __init__.py
│   │   └── test_pipeline.py
│   └── (additional top-level copies of Week-02 source/config/model files)
├── Week_03_DLAC.ipynb
├── Week_04_DLAC.ipynb
├── Week_05_DLAC.ipynb
├── Week_06_DLAC.ipynb
├── Week-07/
│   ├── README.md
│   ├── Week_7_DLAC.ipynb
│   └── DLAC_Week7_Baseline_Detector.pptx
├── Week_08_DLAC.ipynb
├── Week_09_DLAC.ipynb
├── Week_10_DLAC.ipynb
├── Week_11_DLAC.ipynb
└── Week_12_DLAC.ipynb
```

> **Note:** For detailed VisionPort architecture, service endpoints, and deployment instructions, see [`Week-02/README.md`](./Week-02/README.md) and [`Week-02/ARCHITECTURE.md`](./Week-02/ARCHITECTURE.md).

---

## 🛠️ Technologies Used

| Category | Tools & Libraries |
| :--- | :--- |
| **Language & Environment** | Python, Jupyter Notebook, Google Colab |
| **Deep Learning Frameworks** | PyTorch, Torchvision, Ultralytics (YOLOv8) |
| **Inference & Optimization** | ONNX, ONNX Runtime, NVIDIA TensorRT, NVIDIA Triton Inference Server |
| **Computer Vision & Data** | OpenCV, Pillow (PIL), NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Serving & Monitoring** | FastAPI, Pydantic, Starlette TestClient, Docker Compose, Prometheus |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/harsha-vardhann-reddy/Deep-Learning-Session.git
cd Deep-Learning-Session
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install the core packages needed to run the notebooks:

```bash
pip install jupyterlab torch torchvision ultralytics opencv-python pillow numpy pandas matplotlib seaborn onnx onnxruntime fastapi
```

To run the **Week-02 VisionPort** scripts and unit tests specifically:

```bash
cd Week-02
pip install -r requirements.txt
pytest tests/test_pipeline.py -v
```

### 4. Open and explore the notebooks

Launch JupyterLab or Jupyter Notebook from the repository root:

```bash
jupyter lab
```

Or open the repository folder in **VS Code** with the Jupyter extension installed, and select any root-level `Week_XX_DLAC.ipynb` notebook — or `Week-02/Week_2_DLAC.ipynb` and `Week-07/Week_7_DLAC.ipynb` inside their respective folders.

---

## 💡 Notes

- **Outputs preserved:** All original notebooks retain their saved cells, markdown, outputs, and execution results unchanged.
- **GPU acceleration:** Several notebooks (`Week_01_DLAC.ipynb`, `Week_04_DLAC.ipynb`, and `Week_08_DLAC.ipynb`–`Week_12_DLAC.ipynb`) support CUDA GPUs when available and fall back to CPU automatically where supported.
- **Week-02 & Week-07 folders:** Only `Week-02` and `Week-07` are kept as folders because they include supporting project files and presentation slides. Full production deployment instructions for FastAPI, Triton, and Prometheus live inside [`Week-02/README.md`](./Week-02/README.md), and the Week 07 overview and slides are in [`Week-07/README.md`](./Week-07/README.md) and [`Week-07/DLAC_Week7_Baseline_Detector.pptx`](./Week-07/DLAC_Week7_Baseline_Detector.pptx).
- **Google Colab badges:** Existing Colab notebooks preserve their original cell content verbatim; if opening directly from GitHub on Colab, select `Week_XX_DLAC.ipynb` at the repo root (or `Week-02/Week_2_DLAC.ipynb` / `Week-07/Week_7_DLAC.ipynb`) inside the repo picker.

---

## 👤 Author

**Harsha Vardhan Reddy**  
GitHub: [@harsha-vardhann-reddy](https://github.com/harsha-vardhann-reddy)
