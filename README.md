# 🚀 YOLOv5 Edge AI Pipeline

### Training → Validation → Metrics → Quantization → Benchmark → TFLite Export

An end-to-end object detection pipeline designed for **edge AI deployment**.
This repository demonstrates fine-tuning YOLOv5 models, evaluating performance, optimizing via quantization, and exporting models for real-time inference on mobile and embedded devices.

---

## 📌 Highlights

* 🏋️ Fine-tune pretrained YOLOv5 models
* 🔍 Validate on single images and batches
* 📊 Custom evaluation metrics (IoU, Precision, Recall, F1-score)
* ⚡ Latency benchmarking (CPU / GPU)
* 📦 Export to TensorFlow Lite (FP32 / FP16)
* 🔧 INT8 quantization with calibration dataset
* 📱 Designed for mobile and embedded AI systems

---

## 🧠 Why This Repo

Most repositories stop at training.
This project focuses on the **complete edge deployment lifecycle**:

* Model training
* Evaluation
* Optimization (FP16, INT8)
* Performance benchmarking
* Deployment-ready exports

---

## 📁 Project Structure

```
yolov5-edge-pipeline/
│
├── train.py
├── validate.py
├── inference.py
├── export_tflite.py
├── quantize_int8.py
├── benchmark.py
│
├── configs/
│   └── data.yaml
│
├── scripts/
│   ├── train.sh
│   └── export.sh
│
├── utils/
│   └── metrics.py
│
├── outputs/
├── runs/
└── sample_images/
```

---

## ⚙️ Installation

```bash
git clone https://github.com/merlinrejik/yolov5-edge-pipeline.git
cd yolov5-edge-pipeline

pip install -r requirements.txt
```

---

## 📂 Dataset Configuration

```yaml
train: path/to/train/images
val: path/to/val/images

nc: 2
names: ["class1", "class2"]
```

---

## 🏋️ Training

```bash
bash scripts/train.sh
```

Custom:

```bash
bash scripts/train.sh --epochs 100 --batch 8
```

---

## 🔍 Validation

```bash
python validate.py
```

Supports:

* Single image
* Batch folder

Outputs saved in `outputs/`.

---

## 📊 Metrics

Implemented in `utils/metrics.py`:

* IoU (Intersection over Union)
* Precision / Recall
* F1-score
* Latency (ms)

Example:

```
Precision : 0.91
Recall    : 0.88
F1 Score  : 0.89
Latency   : 23.4 ms ± 1.2
```

---

## 📦 Export to TensorFlow Lite

```bash
bash scripts/export.sh
```

Outputs:

* FP32 model
* FP16 optimized model

---

## 🔧 INT8 Quantization

```bash
python quantize_int8.py
```

Features:

* Representative dataset calibration
* Full integer quantization
* Optimized for edge inference

> ⚠️ Requires SavedModel format before conversion

```bash
yolo export model=best.pt format=saved_model
```

---

## 📊 Benchmarking

```bash
python benchmark.py
```

Measures:

* Inference latency (ms)
* CPU vs GPU performance
* FP32 vs FP16 vs INT8 comparison

---

## 📱 Edge Deployment

Designed for:

* Mobile devices (Android / iOS)
* Embedded systems (ARM-based SoCs)
* Real-time object detection
* Low-latency AI pipelines

---

## ⚠️ NPU Acceleration

True NPU benchmarking requires platform-specific SDKs:

* Qualcomm SNPE
* QNN SDK

> Planned as future work.

---

## 🚀 Future Work

* Snapdragon NPU deployment (SNPE / QNN)
* INT8 accuracy benchmarking
* ONNX / TensorRT support
* Android demo application
* Real-time video inference

---

## ⚠️ Notes

* Update dataset paths in `configs/data.yaml`
* GPU recommended for training
* FP16/INT8 improve performance on supported hardware

---

## 🧑‍💻 Author

**Merlin Reji**
GitHub: https://github.com/merlinrejik
AI/ML Engineer | Edge AI | Real-Time Systems

---

## ⭐ Support

If you found this useful, consider giving it a star ⭐
