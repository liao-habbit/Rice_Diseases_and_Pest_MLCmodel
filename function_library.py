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

def show_grad_cam_result(model_type, check_point_path, test_dataset,  num):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei"]
    plt.rcParams["axes.unicode_minus"] = False
    class_names = [
        "褐飛蝨(危害狀)", "褐飛蝨(蟲體)", "白穗", "象鼻蟲", "象鼻蟲(蟲卵)",
        "白葉枯病", "胡麻葉枯病", "葉稻熱病", "捲葉蟲(食痕)", "捲葉蟲(縱苞)",
        "紋枯病", "白尖病", "稻心蠅"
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


