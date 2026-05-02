from ultralytics import YOLO

def export():
    model = YOLO("runs/train/yolov5_finetune/weights/best.pt")

    # FP32
    model.export(format="tflite")

    # FP16
    model.export(format="tflite", half=True)

if __name__ == "__main__":
    export()