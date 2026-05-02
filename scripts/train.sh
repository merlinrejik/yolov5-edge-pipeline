#!/bin/bash

# Exit on error
set -e

echo "🚀 Starting YOLOv5 Training..."

# Default values
DATA_CONFIG="configs/data.yaml"
MODEL="yolov5s.pt"
EPOCHS=50
IMG_SIZE=640
BATCH=16
DEVICE=0
PROJECT="runs/train"
NAME="yolov5_finetune"

# Allow overrides via CLI
while [[ $# -gt 0 ]]; do
  case $1 in
    --data) DATA_CONFIG="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --img) IMG_SIZE="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    *) echo "❌ Unknown parameter: $1"; exit 1 ;;
  esac
done

echo "📌 Config:"
echo "Data: $DATA_CONFIG"
echo "Model: $MODEL"
echo "Epochs: $EPOCHS"
echo "Image Size: $IMG_SIZE"
echo "Batch Size: $BATCH"
echo "Device: $DEVICE"
echo "Run Name: $NAME"

# Run training
python train.py \
  --data "$DATA_CONFIG" \
  --model "$MODEL" \
  --epochs "$EPOCHS" \
  --img "$IMG_SIZE" \
  --batch "$BATCH" \
  --device "$DEVICE" \
  --name "$NAME"

echo "✅ Training Completed!"