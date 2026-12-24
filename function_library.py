import matplotlib.pyplot as plt
import numpy as np 
from sklearn.metrics import classification_report
import timm
import torch
import torch.nn as nn 
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from shintai import test_dataset
from PartialConv2d import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()
    train_loss = 0.0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().to(device)
        outputs = model(images)
        optimizer.zero_grad()
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * images.size(0)
    train_loss /= len(train_loader.dataset)
    return model, train_loss

def train_one_epoch_convnext_classifier(model, train_loader, criterion, optimizer):
    model.eval()
    model.head.train() 
    train_loss = 0.0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().to(device)
        outputs = model(images)
        optimizer.zero_grad() 
        loss = criterion(outputs, labels) 
        loss.backward() 
        optimizer.step()
        train_loss +=  loss.item() * images.size(0)
    train_loss /=  len(train_loader.dataset) 
    return model, train_loss

def train_one_epoch_mobilenet_classifier(model, train_loader, criterion, optimizer):
    model.eval()
    model.conv_head.train()
    model.norm_head.train()
    model.classifier.train()
    train_loss = 0.0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().to(device)
        outputs = model(images)
        optimizer.zero_grad() # 先清除梯度
        loss = criterion(outputs, labels) # 計算訓練損失
        loss.backward() # 計算梯度
        optimizer.step() # 根據梯度調整權重
        train_loss +=  loss.item() * images.size(0)
    train_loss /=  len(train_loader.dataset)
    return model, train_loss

def kd_loss_mse(s_logits, t_logits):
    return F.mse_loss(s_logits, t_logits, reduction='mean')

def train_one_epoch_kd(teacher, student, train_loader, alpha, criterion, optimizer):
    teacher.eval()
    student.train()
    train_loss, train_gt_loss, train_kd_loss =  0.0, 0.0, 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device).float()
        with torch.no_grad():
            t_logits = teacher(images)          # 老師的 logit
        s_logits = student(images)
        loss_gt = criterion(s_logits, labels)
        loss_kd = kd_loss_mse(s_logits, t_logits) 
        loss = (1-alpha)*loss_gt+alpha*loss_kd
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * images.size(0)
        train_gt_loss += loss_gt.item() * images.size(0)
        train_kd_loss += loss_kd.item() * images.size(0)
    train_loss /= len(train_loader.dataset)
    train_gt_loss /= len(train_loader.dataset)
    train_kd_loss /= len(train_loader.dataset)
    return student, train_loss, train_gt_loss, train_kd_loss

def validate_one_epoch(model, valid_loader, criterion):
    model.eval()
    valid_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in valid_loader:
            images = images.to(device)
            labels = labels.float().to(device)
            outputs = model(images) 
            loss = criterion(outputs, labels) 
            valid_loss +=  loss.item() * images.size(0) 
            probs = torch.sigmoid(outputs)
            preds = (probs >=  0.5).int()
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu().int())
        valid_loss /=  len(valid_loader.dataset)
        all_preds = torch.cat(all_preds, dim = 0).numpy() 
        all_labels = torch.cat(all_labels, dim = 0).numpy() 
    return model, valid_loss, all_preds, all_labels

def test(model, test_loader, criterion):
    _, _, all_preds, all_labels = validate_one_epoch(model, test_loader, criterion)
    report = classification_report(
        all_labels, 
        all_preds, 
        target_names = [str(i) for i in range(1, 14)], 
        zero_division = np.nan,
        digits= 3
    )
    return print(report)

def test_result(model_type, check_point_path, pos_weight, test_dataset, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_type, pretrained = False, num_classes = 13).to(device)
    model.load_state_dict(torch.load(check_point_path, map_location = device, weights_only = True))
    test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)
    criterion = nn.BCEWithLogitsLoss(pos_weight = pos_weight.to(device))
    test(model, test_loader, criterion)
    return model

def test_result_augmented(model_type, check_point_path, pos_weight, test_dataset, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_type, pretrained=False, num_classes=13).to(device)   # 改這行
    model.load_state_dict(torch.load(check_point_path, map_location = device, weights_only = True))
    test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)
    criterion = nn.BCEWithLogitsLoss(pos_weight = pos_weight.to(device))
    test(model, test_loader, criterion)
    return model

def show_grad_cam_result_augmented(model_type, check_point_path, test_dataset,  num):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei"]
    plt.rcParams["axes.unicode_minus"] = False
    class_names = [
        "褐飛蝨(危害狀)", "褐飛蝨(蟲體)", "白穗", "象鼻蟲", "象鼻蟲(蟲卵)",
        "白葉枯病", "胡麻葉枯病", "葉稻熱病", "捲葉蟲(食痕)", "捲葉蟲(縱苞)",
        "紋枯病", "白尖病", "稻心蠅"
    ]
    
    model = build_model(model_type, pretrained=False, num_classes=13).to(device)  # 改這行
    model.load_state_dict(torch.load(check_point_path, map_location=device, weights_only=True))
    model.eval()
    image, label = test_dataset[num]
    positive_classes = torch.where(label == 1)[0].tolist()
    if len(positive_classes) == 0:
        print("No positive labels found.")
        return
    rgb_img = image.permute(1, 2, 0).cpu().numpy().astype(np.float32)
    input_tensor = image.unsqueeze(0).to(device).requires_grad_(True)
    outputs = model(input_tensor)
    probs = torch.sigmoid(outputs)
    preds = (probs >= 0.5).int()
    predicted_classes = torch.where(preds[0].cpu() == 1)[0].tolist()
    true_names = [class_names[i] for i in positive_classes]
    pred_names = [class_names[i] for i in predicted_classes]
    if model_type == "convnextv2_tiny.fcmae_ft_in22k_in1k":
        targets_layer = [model.m.stages[3].blocks[-1]]     
    elif model_type == "mobilenetv4_conv_medium.e500_r224_in1k":
        targets_layer = [model.m.blocks[4][0]]
    else:
        pass
    with GradCAM(model=model, target_layers=targets_layer) as cam:
        for class_idx in positive_classes:
            targets = [ClassifierOutputTarget(class_idx)]
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
            visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.85)
            plt.figure(figsize=(8, 8))
            plt.imshow(visualization)
            plt.title(
                f"真實類別: {', '.join(true_names)}\n"
                f"預測類別: {', '.join(pred_names) if pred_names else '無預測類別'}"
            )
            plt.axis("off")
            plt.show()

def show_grad_cam_result(model_type, check_point_path, test_dataset,  num):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei"]
    plt.rcParams["axes.unicode_minus"] = False
    class_names = [
        "褐飛蝨(危害狀)", "褐飛蝨(蟲體)", "白穗", "象鼻蟲", "象鼻蟲(蟲卵)",
        "白葉枯病", "胡麻葉枯病", "葉稻熱病", "捲葉蟲(食痕)", "捲葉蟲(縱苞)",
        "紋枯病", "稻心蠅", "白尖病"
    ]
    model = timm.create_model(model_type, pretrained=False, num_classes=13).to(device)
    model.load_state_dict(torch.load(check_point_path, map_location=device, weights_only=True))
    model.eval()
    image, label = test_dataset[num]
    positive_classes = torch.where(label == 1)[0].tolist()
    if len(positive_classes) == 0:
        print("No positive labels found.")
        return
    rgb_img = image.permute(1, 2, 0).cpu().numpy().astype(np.float32)
    input_tensor = image.unsqueeze(0).to(device).requires_grad_(True)
    outputs = model(input_tensor)
    probs = torch.sigmoid(outputs)
    preds = (probs >= 0.5).int()
    predicted_classes = torch.where(preds[0].cpu() == 1)[0].tolist()
    true_names = [class_names[i] for i in positive_classes]
    pred_names = [class_names[i] for i in predicted_classes]
    if model_type == "convnextv2_tiny.fcmae_ft_in22k_in1k":
        targets_layer = [model.stages[3].blocks[-1]]
    elif model_type == "mobilenetv4_conv_medium.e500_r224_in1k":
        targets_layer = [model.blocks[4][0]]
    else:
        pass
    with GradCAM(model=model, target_layers=targets_layer) as cam:
        for class_idx in positive_classes:
            targets = [ClassifierOutputTarget(class_idx)]
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
            visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.85)
            plt.figure(figsize=(8, 8))
            plt.imshow(visualization)
            plt.title(
                f"真實類別: {', '.join(true_names)}\n"
                f"預測類別: {', '.join(pred_names) if pred_names else '無預測類別'}"
            )
            plt.axis("off")
            plt.show()

@torch.no_grad()
@torch.no_grad()
def extract_outputs(model_type, check_point_path, test_dataset,
                    threshold=0.5, batch_size=32):
    model = timm.create_model(model_type, pretrained=False,
                              num_classes=13).to(device)
    model.load_state_dict(torch.load(check_point_path, map_location=device,
                                     weights_only=True))
    model.eval()

    features, labels, preds = [], [], []
    for images, targets in DataLoader(test_dataset, batch_size=batch_size,
                                      shuffle=False):
        fmap = model.forward_features(images.to(device))
        feat = model.forward_head(fmap, pre_logits=True)
        probs = torch.sigmoid(model.get_classifier()(feat))
        features.append(feat.cpu())
        preds.append((probs >= threshold).cpu())
        labels.append(targets == 1)

    return (torch.cat(features).numpy(),
            torch.cat(labels).numpy(),
            torch.cat(preds).numpy())


def show_tsne_result(model_type, check_point_path, test_dataset,
                     perplexity=30, num=None, seed=42, threshold=0.5):
    """
    perplexity: 單一數值或 list，例如 30 或 [5, 30, 50]
    num: 若指定，會用星號標出該筆測試資料
    """
    CLASS_NAMES = [
        "褐飛蝨(危害狀)", "褐飛蝨(蟲體)", "白穗", "象鼻蟲", "象鼻蟲(蟲卵)",
        "白葉枯病", "胡麻葉枯病", "葉稻熱病", "捲葉蟲(食痕)", "捲葉蟲(縱苞)",
        "紋枯病", "稻心蠅", "白尖病"
    ]
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei"]
    plt.rcParams["axes.unicode_minus"] = False

    features, labels, preds = extract_outputs(
        model_type, check_point_path, test_dataset, threshold)
    n = len(features)

    features = normalize(features)
    if features.shape[1] > 50 and n > 50:
        features = PCA(n_components=50, random_state=seed).fit_transform(features)

    perplexities = [perplexity] if np.isscalar(perplexity) else perplexity
    label_count = labels.sum(axis=1)
    cmap = plt.get_cmap("tab20")

    # ===== 多標籤預測結果分組 =====
    multi = label_count > 1
    exact = multi & (preds == labels).all(axis=1)
    hit = (preds & labels).any(axis=1)
    partial = multi & hit & ~exact
    wrong = multi & ~hit

    groups = [  # (名稱, mask, 顏色, 形狀, 大小)
        ("多標籤完全正確", exact,   "green",  "s", 30),
        ("多標籤部分正確", partial, "orange", "^", 40),
        ("多標籤完全錯誤", wrong,   "red",    "X", 45),
    ]

    for p in perplexities:
        if not 0 < p < n:
            print(f"略過 perplexity={p}：必須大於 0 且小於樣本數 {n}")
            continue

        emb = TSNE(n_components=2, perplexity=p, init="pca",
                   learning_rate="auto", random_state=seed).fit_transform(features)

        fig, axes = plt.subplots(3, 5, figsize=(22, 13))
        axes = axes.ravel()

        # ===== 總覽圖 =====
        ax = axes[0]
        ax.scatter(*emb[label_count == 0].T, s=10, marker="o",
                   color="lightgray", label="無標籤")
        for c, name in enumerate(CLASS_NAMES):
            mask = labels[:, c] & (label_count == 1)
            ax.scatter(*emb[mask].T, s=10, marker="o", color=cmap(c), label=name)
        for title, mask, color, marker, size in groups:
            ax.scatter(*emb[mask].T, s=size, marker=marker, color=color,
                       edgecolors="black", linewidths=0.5, label=title)
        ax.set_title(f"總覽 (多標籤完全正確 {exact.sum()}/{multi.sum()})")

        # ===== 各類別圖 =====
        for c, name in enumerate(CLASS_NAMES):
            ax = axes[c + 1]
            positive = labels[:, c]

            # 不含該類別的樣本（灰色背景）
            ax.scatter(*emb[~positive].T, s=8, marker="o", color="lightgray")

            # 含該類別的單標籤樣本
            ax.scatter(*emb[positive & ~multi].T, s=10, marker="o", color=cmap(c))

            # 含該類別的多標籤樣本，依預測結果區分
            for title, mask, color, marker, size in groups:
                ax.scatter(*emb[positive & mask].T, s=size, marker=marker,
                           color=color, edgecolors="black", linewidths=0.5)

            ax.set_title(f"{name} (n={positive.sum()}, 多標籤={(positive & multi).sum()})")

        # ===== 座標軸、星號標記 =====
        for i, ax in enumerate(axes):
            ax.set_xticks([])
            ax.set_yticks([])
            if i > len(CLASS_NAMES):
                ax.axis("off")
            elif num is not None:
                ax.scatter(*emb[num], marker="*", s=200,
                           color="yellow", edgecolors="black", zorder=5)

        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=9, markerscale=1.5)
        fig.suptitle(f"mobilenetv4 (linear-probe) | perplexity={p}", fontsize=16)
        plt.tight_layout(rect=[0, 0.06, 1, 0.96])
        plt.show()


# show_tsne_result("convnextv2_tiny.fcmae_ft_in22k_in1k", rf"weight\convnextV2_tiny_study_finetune_classifier(20261211)_best_trial.pth", test_dataset)
# show_tsne_result("mobilenetv4_conv_medium.e500_r224_in1k", rf"weight\mobilenetv4_study__finetune_classifier(20261211)_best_trial.pth", test_dataset)

