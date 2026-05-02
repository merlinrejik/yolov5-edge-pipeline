from ultralytics import YOLO

model = YOLO("best.pt")

results = model("sample_images/test.jpg")

for r in results:
    print(r.boxes)