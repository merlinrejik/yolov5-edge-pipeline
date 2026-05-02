import torch
from ultralytics import YOLO

def train():
    model = YOLO("yolov5s.pt")  # pretrained

    model.train(
        data="configs/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        project="runs/train",
        name="yolov5_finetune",
    )

if __name__ == "__main__":
    train()