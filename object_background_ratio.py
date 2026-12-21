import json
import pandas as pd
import matplotlib.pyplot as plt
import os
# 讀取 COCO JSON
json_path = rf"dataset\revise_annotations_train.json"
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 建立類別 ID 與名稱的對照表
categories = {cat["id"]: cat["name"] for cat in data["categories"]}
# 建立影像 ID 與影像大小的對照表
images = {img["id"]: {"file_name": img["file_name"], "width": img["width"], "height": img["height"], "image_size": img["width"] * img["height"]} for img in data["images"]}
# 整理 Annotation
records = []
for ann in data["annotations"]:
    image_info = images[ann["image_id"]]
    records.append({"category_id": ann["category_id"], "category": categories[ann["category_id"]], "image_id": ann["image_id"], "file_name": image_info["file_name"], "object_area": ann["area"], "bbox_area": ann["bbox"][2] * ann["bbox"][3], "image_width": image_info["width"], "image_height": image_info["height"], "image_size": image_info["image_size"]})


df = pd.DataFrame(records)
print(df.head())

# 計算物件框與照片大小的比例
df["bbox_ratio"] = df["bbox_area"] / df["image_size"] * 100
# 根據類別分組統計
summary = df.groupby("category")["bbox_ratio"].agg(["count", "mean", "median", "std", "min", "max"])
print(summary)
# 繪製盒狀圖
plt.figure(figsize=(12, 6))
df.boxplot(column="bbox_ratio", by="category", grid=False, showfliers=True)
plt.axhline(y=30, color="red", linestyle="--", linewidth=1.5, label="30%")
plt.axhline(y=50, color="red", linestyle="--", linewidth=1.5, label="50%")
plt.title("Bounding Box Area Ratio by Category")
plt.suptitle("")
plt.xlabel("Category")
plt.ylabel("Bounding Box / Image Area (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 6))
df.boxplot(column="bbox_ratio", by="category", grid=False, showfliers=True)
plt.axhline(y=30, color="red", linestyle="--", linewidth=1.5, label="30%")
plt.axhline(y=50, color="red", linestyle="--", linewidth=1.5, label="50%")
plt.yscale("log")
plt.title("Bounding Box Area Ratio by Category")
plt.suptitle("")
plt.xlabel("Category")
plt.ylabel("Bounding Box / Image Area (%) - Log Scale")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

import json
import pandas as pd
import matplotlib.pyplot as plt
import os
# 讀取 COCO JSON
json_path = rf"dataset\revise_annotations_train.json"
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

    
# 建立類別 ID 與名稱的對照表
categories = {cat["id"]: cat["name"] for cat in data["categories"]}
# 建立影像 ID 與影像大小的對照表
images = {img["id"]: {"file_name": img["file_name"], "width": img["width"], "height": img["height"], "image_size": img["width"] * img["height"]} for img in data["images"]}
# 整理 Annotation
records = []
for ann in data["annotations"]:
    image_info = images[ann["image_id"]]
    records.append({"category_id": ann["category_id"], "category": categories[ann["category_id"]], "image_id": ann["image_id"], "file_name": image_info["file_name"], "object_area": ann["area"], "bbox_area": ann["bbox"][2] * ann["bbox"][3], "image_width": image_info["width"], "image_height": image_info["height"], "image_size": image_info["image_size"]})


df = pd.DataFrame(records)
print(df.head())

# 計算物件框與照片大小的比例
df["bbox_ratio"] = df["bbox_area"] / df["image_size"] * 100
# 根據類別分組統計
summary = df.groupby("category")["bbox_ratio"].agg(["count", "mean", "median", "std", "min", "max"])
print(summary)
# 繪製盒狀圖
plt.figure(figsize=(12, 6))
df.boxplot(column="bbox_ratio", by="category", grid=False, showfliers=True)
plt.axhline(y=30, color="red", linestyle="--", linewidth=1.5, label="30%")
plt.axhline(y=50, color="red", linestyle="--", linewidth=1.5, label="50%")
plt.title("Bounding Box Area Ratio by Category")
plt.suptitle("")
plt.xlabel("Category")
plt.ylabel("Bounding Box / Image Area (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 6))
df.boxplot(column="bbox_ratio", by="category", grid=False, showfliers=True)
plt.axhline(y=30, color="red", linestyle="--", linewidth=1.5, label="30%")
plt.axhline(y=50, color="red", linestyle="--", linewidth=1.5, label="50%")
plt.yscale("log")
plt.title("Bounding Box Area Ratio by Category")
plt.suptitle("")
plt.xlabel("Category")
plt.ylabel("Bounding Box / Image Area (%) - Log Scale")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

import seaborn as sns

# 繪製 Bounding Box Area 盒狀圖
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x="category", y="bbox_area", showfliers=True)
plt.axhline(y=256, color="red", linestyle="--", linewidth=1.5, label="256")
plt.axhline(y=1684, color="red", linestyle="--", linewidth=1.5, label="1684")
plt.xlabel("Category")
plt.ylabel("Bounding Box Area (pixels²)")
plt.title("Bounding Box Area Distribution by Category")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x="category", y="bbox_area", showfliers=True)
plt.axhline(y=256, color="red", linestyle="--", linewidth=1.5, label="16x16")
plt.axhline(y=1684, color="red", linestyle="--", linewidth=1.5, label="42x42")
plt.axhline(y=4239, color="red", linestyle="--", linewidth=1.5, label="4239")
plt.axhline(y=50176, color="red", linestyle="--", linewidth=1.5, label="224x224")
plt.yscale("log")
plt.xlabel("Category")
plt.ylabel("Bounding Box Area (pixels²) - Log Scale")
plt.title("Bounding Box Area Distribution by Category")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()