#!/bin/bash

# Exit on error
set -e

echo "📦 Starting TFLite Export..."

# Default values
WEIGHTS="runs/train/yolov5_finetune/weights/best.pt"
IMG_SIZE=640
DEVICE="cpu"

# Allow overrides
while [[ $# -gt 0 ]]; do
  case $1 in
    --weights) WEIGHTS="$2"; shift 2 ;;
    --img) IMG_SIZE="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    *) echo "❌ Unknown parameter: $1"; exit 1 ;;
  esac
done

echo "📌 Config:"
echo "Weights: $WEIGHTS"
echo "Image Size: $IMG_SIZE"
echo "Device: $DEVICE"

# Export FP32
echo "🔹 Exporting FP32 TFLite..."
python export_tflite.py \
  --weights "$WEIGHTS" \
  --img "$IMG_SIZE" \
  --device "$DEVICE" \
  --precision fp32

# Export FP16
echo "🔹 Exporting FP16 TFLite..."
python export_tflite.py \
  --weights "$WEIGHTS" \
  --img "$IMG_SIZE" \
  --device "$DEVICE" \
  --precision fp16

echo "✅ Export Completed!"