import os
import json
import math
import random
import pandas as pd
from PIL import Image
csv_file = rf"dataset\train.csv"
json_file = rf"dataset\revise_annotations_train.json"
output_dir = rf"C:\Users\user\Desktop\shitai\train_augmented" 
image_root = r"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\train"
image_size = (224, 224)
random.seed(42)

n_per_scale = 1
aspect_noise = 0.05
scale_ranges = {
    "Detail": (0.05, 0.10),
    "Foreground": (0.02, 0.05),
    "Distant": (0.01, 0.02)
}

augmentation_classes = None
augmentation_classes = ["bs", "rl02"]
df = pd.read_csv(csv_file)
with open(json_file, "r", encoding="utf-8") as f:
    coco = json.load(f)
images = {img["id"]: img for img in coco["images"]}
categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
csv_by_filename = {
    os.path.basename(str(row["image_path"])): row
    for _, row in df.iterrows()
}
# ==============================
# Crop function
# ==============================
def crop_image(image, cx, cy, crop_w, crop_h):
    W, H = image.size
    crop_w = max(1, int(math.ceil(crop_w)))
    crop_h = max(1, int(math.ceil(crop_h)))
    left = int(math.floor(cx - crop_w / 2))
    top = int(math.floor(cy - crop_h / 2))
    right = left + crop_w
    bottom = top + crop_h
    canvas = Image.new("RGB", (crop_w, crop_h), (0, 0, 0))
    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(W, right)
    src_bottom = min(H, bottom)
    if src_right > src_left and src_bottom > src_top:
        region = image.crop((src_left, src_top, src_right, src_bottom))
        canvas.paste(region, (src_left - left, src_top - top))
    return canvas, (left, top, right, bottom)
# ==============================
# Calculate crop dimensions
# ==============================
def get_crop_size(bbox_w, bbox_h, occupancy):
    bbox_area = bbox_w * bbox_h
    crop_area = bbox_area / occupancy
    aspect_ratio = bbox_w / bbox_h
    noise = random.uniform(1 - aspect_noise, 1 + aspect_noise)
    crop_ratio = aspect_ratio * noise
    crop_w = math.sqrt(crop_area * crop_ratio)
    crop_h = math.sqrt(crop_area / crop_ratio)
    crop_w = max(crop_w, bbox_w)
    crop_h = max(crop_h, bbox_h)
    return crop_w, crop_h
# ==============================
# Find visible annotations
# ==============================
def get_visible_labels(crop_box, annotations, image_id):
    left, top, right, bottom = crop_box
    labels = set()
    for ann in annotations:
        if ann["image_id"] != image_id:
            continue
        x, y, w, h = ann["bbox"]
        inter_w = max(0, min(right, x + w) - max(left, x))
        inter_h = max(0, min(bottom, y + h) - max(top, y))
        intersection = inter_w * inter_h
        bbox_area = w * h
        if bbox_area > 0 and intersection / bbox_area >= 0.3:
            category_id = ann["category_id"]
            if category_id in categories:
                labels.add(categories[category_id])
    return labels
# ==============================
# Main augmentation
# ==============================
os.makedirs(output_dir, exist_ok=True)
records = []
augmentation_count = {}
for ann in coco["annotations"]:
    image_id = ann["image_id"]
    category_id = ann["category_id"]
    if category_id not in categories:
        continue
    target_column = categories[category_id]
    if augmentation_classes is not None and target_column not in augmentation_classes:
        continue
    image_info = images[image_id]
    filename = os.path.basename(image_info["file_name"])
    if filename not in csv_by_filename:
        continue
    source_row = csv_by_filename[filename]
    image_path = os.path.join(image_root, os.path.basename(str(source_row["image_path"])))
    if not os.path.exists(image_path):
        continue
    image = Image.open(image_path).convert("RGB")
    W, H = image.size
    x, y, bbox_w, bbox_h = ann["bbox"]
    if bbox_w <= 0 or bbox_h <= 0:
        continue
    for scale_name, (p_min, p_max) in scale_ranges.items():
        for i in range(n_per_scale):
            occupancy = random.uniform(p_min, p_max)
            crop_w, crop_h = get_crop_size(bbox_w, bbox_h, occupancy)
            cx = x + bbox_w / 2
            cy = y + bbox_h / 2
            cropped, crop_box = crop_image(image, cx, cy, crop_w, crop_h)
            cropped = cropped.resize(image_size, Image.Resampling.LANCZOS)
            visible_labels = get_visible_labels(crop_box, coco["annotations"], image_id)
            if target_column not in visible_labels:
                continue
            save_name = rf"{image_id}_{ann['id']}_{scale_name}_{i}.jpg"
            save_path = os.path.join(output_dir, save_name)
            cropped.save(save_path, quality=95)
            new_row = source_row.copy()
            new_row["image_path"] = save_path
            for column in categories.values():
                if column in new_row.index:
                    new_row[column] = int(column in visible_labels)
            records.append(new_row)
            augmentation_count[scale_name] = augmentation_count.get(scale_name, 0) + 1
# ==============================
# Save augmented CSV
# ==============================
if records:
    augmented_df = pd.DataFrame(records)
    augmented_df.to_csv(os.path.join(output_dir, "augmented.csv"), index=False, encoding="utf-8-sig")
    combined_df = pd.concat([df, augmented_df], ignore_index=True)
    combined_df.to_csv(os.path.join(output_dir, "train_augmented.csv"), index=False, encoding="utf-8-sig")
print("Augmentation completed.")
print("Generated images:", len(records))
print("Scale distribution:", augmentation_count)

