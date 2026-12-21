# 套件
import cv2
import json
import numpy as np 
import os
import pandas as pd 
from pycocotools.coco import COCO
from pathlib import Path

# 資料路徑
path = ["train","valid", "test"]
annotation_path = [rf"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\{name}\_annotations.coco.json"  for name in path]
image_folder = [rf"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\{name}" for name in path]
csv_file = [rf"C:\Users\user\Desktop\shitai\dataset\{name}.csv" for name in path]

# 檢查標註資料的圖片檔名所對應之照片是否出現在照片資料夾中
def check_annotation_images_in_folder(annotation_path, image_folder):
    """
        annotation_path: 標註檔案路徑
        image_folder: 照片資料夾路徑
    """
    folder_images = set([f for f in os.listdir(image_folder) if f.endswith(".jpg")])
    annotation = COCO(annotation_path)
    annotation_images = set([f['file_name']for f in annotation.dataset["images"]])
    missing_images = annotation_images - folder_images
    extra_images = folder_images - annotation_images
    if missing_images:
                print(f"Missing images in {image_folder}:")
                for image in sorted(missing_images):
                    print(f"  {image}")
    if extra_images:
        print(f"Extra images in {image_folder}:")
        for image in sorted(extra_images):
            print(f"  {image}")
    if not missing_images and not extra_images:
        print(f"OK: {image_folder}")

for path, folder in zip(annotation_path, image_folder):
    check_annotation_images_in_folder(path, folder)

# 繪製物件框
def draw_annotations(img, annotations):
    annotated_img = img.copy()
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        cv2.rectangle(annotated_img, pt1=(int(x),int(y)), 
                        pt2 = (int(x+w),int(y+h)), color=(0, 0, 255),
                        thickness = 10)
        try:
            poly = ann["segmentation"][0]
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated_img, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
        except (KeyError, TypeError, IndexError):
            pass
    return annotated_img

# 檢視照片內的物件與物件框的方向是否一致，若不一致則修改圖片方向
def confirm_bbox(json_path, image_folder):
    annotation = COCO(json_path)
    image_ids = annotation.getImgIds()
    current_idx, rotate_state = 0, 0 
    total_images = len(image_ids)
    cv2.namedWindow("Image Viewer", cv2.WINDOW_NORMAL)
    while True:
        img_id = image_ids[current_idx]
        img_info = annotation.loadImgs(img_id)[0]
        img_path = os.path.join(image_folder, img_info['file_name'])
        image = cv2.imread(img_path)
        current_image = image.copy()
        if rotate_state == 1:
            current_image = cv2.rotate(current_image, cv2.ROTATE_90_CLOCKWISE)
        elif rotate_state == 2:
            current_image = cv2.rotate(current_image, cv2.ROTATE_180)
        elif rotate_state == 3:
            current_image = cv2.rotate(current_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        ann_ids = annotation.getAnnIds(imgIds=img_id)
        annotations = annotation.loadAnns(ann_ids)
        annotated = draw_annotations(current_image, annotations)
        h_img, w_img = annotated.shape[:2]
        max_height, max_width = 800, 1280
        scale = min(max_height / h_img, max_width / w_img,)
        if scale < 1.0:
            new_w = int(w_img * scale)
            new_h = int(h_img * scale)
            cv2.resizeWindow("Image Viewer", new_w, new_h)
        else:
            cv2.resizeWindow("Image Viewer", w_img, h_img)
        title = f"Image Viewer [{current_idx + 1}/{total_images}] - {img_info['file_name']}"
        cv2.imshow("Image Viewer", annotated)
        cv2.setWindowTitle("Image Viewer", title)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord('r'), ord('R')):
            # 按 R 順時針旋轉 90 度
            rotate_state = (rotate_state + 1) % 4
        elif key in (ord('s'), ord('S')):
            # 按 S 儲存當前旋轉後的圖片
            save_path = img_path
            # 如果路徑包含中文或特殊字元，cv2.imwrite 可能會失敗，標準路徑使用 cv2.imwrite 即可
            success = cv2.imwrite(save_path, current_image)
            if success:
                print(f"已成功儲存旋轉圖片至：{save_path}")
            else:
                print(f"儲存失敗：{save_path}")
        elif key in (ord('d'), ord('D'), 83):  # 下一張
            if current_idx < total_images - 1:
                current_idx += 1
                rotate_state = 0  # 切換時重置旋轉角度
        elif key in (ord('a'), ord('A'), 81):  # 上一張
            if current_idx > 0:
                current_idx -= 1
                rotate_state = 0  # 切換時重置旋轉角度
        elif key in (ord('q'), ord('Q'), 27):  # 退出
            break
    cv2.destroyAllWindows()


for path, folder in zip(annotation_path, image_folder):  
    annotation = COCO(path) 
    confirm_bbox(path, folder)

# 更新標註檔的寬高
for path, folder in zip(annotation_path, image_folder):
    annotation = COCO(path)
    for file in annotation.dataset["images"]:
        img_path = os.path.join(folder, file['file_name'])
        img = cv2.imread(img_path)
        real_h, real_w = img.shape[:2]
        if file["width"] != real_w or file["height"] != real_h:
            print(f"修正圖片 [{file["file_name"]}]: 原標註 ({file['width']}x{file['height']}) -> 真實尺寸 ({real_w}x{real_h})")
            file["width"],file["height"] = real_w, real_h
    save_path = rf"dataset\revise_annotations_{os.path.basename(folder)}.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(annotation.dataset,f,ensure_ascii=False,indent=4)

for path, csv_path, image_dir in zip(annotation_path, csv_file, image_folder):
    rows=[]
    annotation = COCO(path)
    category_ids=sorted(annotation.getCatIds())
    image_ids=annotation.getImgIds()
    for image_id in image_ids:
        image_info=annotation.loadImgs(image_id)[0]
        ann_ids=annotation.getAnnIds(imgIds=[image_id])
        anns=annotation.loadAnns(ann_ids)
        labels={ann["category_id"] for ann in anns}
        row={"id":image_id,"image_path":os.path.join(image_dir, image_info["file_name"])}
        for category_id in category_ids:
            row[str(category_id)]=int(category_id in labels)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(csv_path, index=False,encoding="utf-8-sig")
    print(f"Saved: {csv_path}")





