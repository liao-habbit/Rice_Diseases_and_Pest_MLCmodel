from functools import lru_cache
import torch
from torchvision import transforms
import pandas as pd
import timm
from models.PartialConv2d import PartialConvNeXt
from pathlib import Path
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = Path(__file__).parent

# 順序必須和訓練時的 class_to_idx 完全一致
df = pd.read_excel(BASE/"class_mapping.xlsx", header=None)
CLASS_NAMES = list(df.iloc[1:,1])

def build_convnextv2_tiny(num_classes):
    return timm.create_model(
        "convnextv2_tiny.fcmae_ft_in22k_in1k",
        pretrained=False,  # 之後會載入你的權重，不必下載預訓練權重
        num_classes=num_classes,
    )
def build_mobilenetv4_medium(num_classes):
    return timm.create_model(
        "mobilenetv4_conv_medium.e500_r224_in1k",
        pretrained=False,  # 載入你自己的權重
        num_classes=num_classes,
    )

def build_convnextv2_tiny_augmented(num_classes):
    return PartialConvNeXt(build_convnextv2_tiny(num_classes))

MODEL_CONFIGS = {
    "ConvNeXtV2-Tiny-linear-probe": {
        "builder": build_convnextv2_tiny,
        "weights": BASE / "weights" / "convnextV2_tiny_study_finetune_classifier(20261211)_best_trial.pth",
        "target_layer": lambda m: m.stages[-1],
        "input_size": 224,
    },
    "ConvNeXtV2-Tiny-block": {
        "builder": build_convnextv2_tiny,
        "weights": BASE / "weights" / "convnextV2_tiny_study_finetune_part_of_conv_block(20261215)_best_trial.pth",
        "target_layer": lambda m: m.stages[-1],
        "input_size": 224,
    },
    "ConvNeXtV2-Tiny-finetune": {
        "builder":build_convnextv2_tiny,
        "weights": BASE / "weights" / "convnextV2_tiny_study_finetune_all_layer(20261218)_best_trial.pth",
        "target_layer": lambda m: m.stages[-1],
        "input_size": 224,
    },
    "ConvNeXtV2-Tiny-block-augmented":{
        "builder":  build_convnextv2_tiny_augmented,
        "weights": BASE / "weights" / "convnextV2_tiny_study_finetune_part_of_conv_block_augmented(20261218)_best_trial_best_trial.pth",
        "target_layer": lambda m: m.m.stages[-1],
        "input_size": 224,
    }
    ,
    "MobileNetV4-Conv-Medium-linear-probe": {
        "builder": build_mobilenetv4_medium,
        "weights": BASE / "weights" / "mobilenetv4_study__finetune_classifier(20261211)_best_trial.pth",
        "target_layer": lambda m: m.blocks[-1],
        "input_size": 224,
    },
    "MobileNetV4-Conv-Medium-block": {
        "builder": build_mobilenetv4_medium,
        "weights": BASE / "weights" / "mobilenetv4_conv_medium_study_finetune_part_of_conv_block(20261217)_best_trial.pth",
        "target_layer": lambda m: m.blocks[-1],
        "input_size": 224,
    },
    "MobileNetV4-Conv-Medium-finetune": {
        "builder": build_mobilenetv4_medium,
        "weights": BASE / "weights" / "mobilenetv4_conv_medium_study_finetune_all_layer(20261221)_best_trial.pth",
        "target_layer": lambda m: m.blocks[-1],
        "input_size": 224,
    }
}

NORMALIZE = transforms.ToTensor() 

@lru_cache(maxsize=None)
def load_model(name):
    cfg = MODEL_CONFIGS[name]
    model = cfg["builder"](len(CLASS_NAMES))
    state = torch.load(cfg["weights"], map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model"):
        if key in state:
            state = state[key]
            break
    state = {k.removeprefix("module."): v for k, v in state.items()}
        # 包裝模型的參數名稱多了 "m."；權重檔沒有時，載入到內層
    wrapped = isinstance(model, (PartialConvNeXt))
    if wrapped and not any(k.startswith("m.") for k in state):
        model.m.load_state_dict(state)
    else:
        model.load_state_dict(state)
    return model.to(DEVICE).eval()