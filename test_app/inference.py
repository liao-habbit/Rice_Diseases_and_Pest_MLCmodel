import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import cv2
from model_registry import (CLASS_NAMES, DEVICE, MODEL_CONFIGS, NORMALIZE, load_model)

def make_overlay(original, heatmap):
    base = original.convert("RGB")
    base.thumbnail((1024, 1024))              # 保持原圖比例
    heat = cv2.resize(heatmap, base.size)
    rgb = np.asarray(base, dtype=np.float32) / 255.0
    return Image.fromarray(show_cam_on_image(rgb, heat, use_rgb=True))

def predict(image, model_name, threshold = 0.5):
    cfg = MODEL_CONFIGS[model_name]
    model = load_model(model_name)

    # 前處理要和驗證時一致；疊圖也用同一張，位置才會對齊
    size = cfg["input_size"]
    view = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)  # 縮放 + 中心裁切
    x = NORMALIZE(view).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = model(x).sigmoid()[0].cpu()
    picked = [i for i, p in enumerate(probs) if p >= threshold]

    rgb = np.asarray(view, dtype=np.float32) / 255.0
    overlays = []
    with GradCAM(model=model, target_layers=[cfg["target_layer"](model)]) as cam:
        for i in picked:
            heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(i)])[0]
            img = make_overlay(image, heatmap)
            overlays.append((img, f"{CLASS_NAMES[i]} {probs[i].item():.1%}"))

    scores = {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)}
    return view, overlays, scores, [CLASS_NAMES[i] for i in picked]

