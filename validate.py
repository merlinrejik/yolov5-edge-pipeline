import os
from ultralytics import YOLO

def validate_image(model, image_path):
    results = model(image_path)
    results[0].show()

def validate_folder(model, folder_path):
    for img in os.listdir(folder_path):
        if img.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(folder_path, img)
            results = model(path)
            results[0].save(filename=f"outputs/{img}")

if __name__ == "__main__":
    model = YOLO("runs/train/yolov5_finetune/weights/best.pt")

    mode = input("Enter mode (single/folder): ")

    if mode == "single":
        path = input("Enter image path: ")
        validate_image(model, path)

    elif mode == "folder":
        folder = input("Enter folder path: ")
        validate_folder(model, folder)