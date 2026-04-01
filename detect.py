from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

model.predict(
    source="dataset2\bdd100k\bdd100k\images\10k\val",
    save=True
)