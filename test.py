from ultralytics import YOLO

model = YOLO("runs/detect/train3/weights/best.pt")

model.predict(
    source="Dataset/train/images",
    save=True
)