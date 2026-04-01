import json
import os
from tqdm import tqdm

# JSON path
json_path = r"dataset2\bdd100k_labels_release\bdd100k\labels\bdd100k_labels_images_val.json"

# IMAGE DIRECTORY (IMPORTANT)
image_dir = r"dataset2\bdd100k\bdd100k\images\10k\val"

# OUTPUT (CORRECT STRUCTURE)
output_dir = r"C:\Users\adhit\OneDrive\Desktop\road_object_detection\dataset2\val\labels"
os.makedirs(output_dir, exist_ok=True)

# classes
classes = ["car", "bus", "truck", "person", "rider", "bike", "motorcycle"]

def get_class_id(name):
    if name in classes:
        return classes.index(name)
    return None

# load JSON
with open(json_path, "r") as f:
    data = json.load(f)

# LIMIT DATA (IMPORTANT 🔥)
data = data[:500]

# get available images
available_images = set(os.listdir(image_dir))

for item in tqdm(data):
    img_name = item["name"]

    # ✅ only process existing images
    if img_name not in available_images:
        continue

    label_path = os.path.join(output_dir, img_name.replace(".jpg", ".txt"))

    with open(label_path, "w") as file:
        for obj in item.get("labels", []):
            cls_name = obj["category"]
            cls_id = get_class_id(cls_name)

            if cls_id is None or "box2d" not in obj:
                continue

            box = obj["box2d"]
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

            # convert to YOLO format
            xc = (x1 + x2) / 2 / 1280
            yc = (y1 + y2) / 2 / 720
            w = (x2 - x1) / 1280
            h = (y2 - y1) / 720

            file.write(f"{cls_id} {xc} {yc} {w} {h}\n")