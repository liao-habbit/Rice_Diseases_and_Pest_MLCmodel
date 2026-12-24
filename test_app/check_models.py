import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from model_registry import CLASS_NAMES, DEVICE, MODEL_CONFIGS, load_model

print("類別數:", len(CLASS_NAMES), CLASS_NAMES)

for name, cfg in MODEL_CONFIGS.items():
    try:
        model = load_model(name)
        size = cfg["input_size"]
        x = torch.randn(1, 3, size, size, device=DEVICE)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, len(CLASS_NAMES)), f"輸出形狀錯誤 {out.shape}"
        with GradCAM(model=model, target_layers=[cfg["target_layer"](model)]) as cam:
            cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])
        print(f"[OK]   {name}")
    except Exception as e:
        print(f"[失敗] {name}\n       {type(e).__name__}: {str(e)[:500]}")