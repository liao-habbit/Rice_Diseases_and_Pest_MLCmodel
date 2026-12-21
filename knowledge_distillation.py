
# Knowledge-Distillation 的概念是讓兩個分類器的機率分布接近一致，並透過機率分布的差異微調分類效果較不好的權重
# 目前已知 ConvNeXtV2-Tiny 在隨機微調權重層之後，

# 最佳的水稻病蟲害的分類結果為 macro-F1 = 0.744
# 而 MobileNetV4-Conv-M 的最佳分類結果為 macro-F1 = 0.5904

# 此程式碼想要採用知識蒸餾的方法，使用 ConvNeXtV2-tiny 所輸出的機率分布
# 調整MobileNetV4-Conv-M 的模型，並且驗證 MobileNetV4-Conv-M 的分類結果能否優於 macro-F1  
# 至少讓 MobileNetV4-Conv-M 的分類效果與 ConvNeXtV2-tiny 一樣好
# 各個類別的 macro-F1 如下   
#               precision    recall  f1-score   support

#            1        nan       nan       nan         0
#            2        nan       nan       nan         0
#            3       1.00      0.99      0.99        99
#            4       1.00      0.99      0.99        85
#            5        nan       nan       nan         0
#            6       0.83      1.00      0.91        10
#            7       0.50      0.20      0.29         5
#            8       0.89      0.96      0.93       105
#            9       0.68      1.00      0.81        64
#           10       0.15      0.29      0.20         7
#           11       0.93      0.96      0.95        27
#           12       0.93      1.00      0.97        57
#           13       0.00       nan      0.00         0

#    micro avg       0.88      0.97      0.92       459
#    macro avg       0.69      0.82      0.70       459
# weighted avg       0.90      0.97      0.93       459
#  samples avg       0.93      0.97      0.94       459 
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from shintai import train_dataset,valid_dataset,test_dataset, pos_weight, segemented_train_dataset
import numpy as np
from sklearn.metrics import f1_score
import optuna
from function_library import *

def kd_loss_mse(s_logits, t_logits):
    return F.mse_loss(s_logits, t_logits, reduction='mean')

def load_model_weights(model_type, weight_path, num_classes=13):
    model = timm.create_model(model_type, pretrained=True, num_classes = num_classes).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    return model

def train_one_epoch(teacher, student, train_loader, alpha, criterion, optimizer):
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
        loss = (1-alpha)*loss_gt + alpha*loss_kd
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



num_epochs = 50
patience = 10

def objective(trial, train_dataset, valid_dataset, teacher_model_type, student_model_type, teacher_pth, student_pth):
    alpha = trial.suggest_float("alpha", 0.0, 1.0)
    lr = trial.suggest_float("lr",1e-6,2e-4)
    weight_decay = trial.suggest_float("weight_decay",1e-5,1e-1,log=True)
    batch_size = trial.suggest_categorical("batch_size",[32,64])

    teacher = load_model_weights(teacher_model_type, teacher_pth)
    student = load_model_weights(student_model_type, student_pth)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(dataset=valid_dataset, batch_size=batch_size, shuffle=False)
    criterion_gt = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(student.parameters(), lr = lr, weight_decay = weight_decay)  # 只優化學生
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    
    for p in teacher.parameters():
        p.requires_grad = False 

    best_f1, best_epoch, no_improve = -1, 0, 0
    completed_trials = trial.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    current_best_f1 = max((t.value for t in completed_trials if t.value is not None), default=-1)
    for epoch in range(num_epochs):
        student, train_loss, _, _ = train_one_epoch(teacher, student, train_loader, alpha, criterion_gt, optimizer, device)
        student, valid_loss, all_preds, all_labels = validate_one_epoch(student, valid_loader, criterion_gt)
        valid_f1 = f1_score(all_labels, all_preds, average = "macro", zero_division = np.nan)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
        scheduler.step(valid_f1)
        current_lr = optimizer.param_groups[0]['lr']
        trial.report(valid_f1, epoch)
        if trial.should_prune(): raise optuna.TrialPruned()
        if valid_f1 > best_f1:
            best_f1, best_epoch = valid_f1, epoch + 1
            no_improve = 0
            if valid_f1 > current_best_f1:
                torch.save(student.state_dict(), rf"weight\{trial.study.study_name}_best_trial.pth")
                current_best_f1 = valid_f1
        else:
            no_improve += 1
        print(
            f"Trial {trial.number} "
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Valid Loss: {valid_loss:.4f} "
            f"Macro-F1: {valid_f1:.4f} "
            f"LR: {current_lr:.2e} "
            f"alpha: {alpha:.4f} "
        )
        if no_improve >= patience:
            break
    trial.set_user_attr("best_epoch", best_epoch)
    return best_f1


# 用於計算 MobileNetV4 的損失值 logit
def main():
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GPSampler(seed=42),
        study_name="kd_mobilenetv4_study",
        storage="sqlite:///kd_mobilenetv4_study2.db",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10,
        ),
        load_if_exists=True
    )
    study.optimize(lambda trial: 
        objective(trial, train_dataset, valid_dataset,
                  teacher_model_type="",
                  student_model_type="",
                  teacher_pth="",
                  student_pth=""), n_trials = 50)
    print("Best Trial:")
    print(f"Macro-F1: {study.best_value:.4f}")
    print("Best Parameters:")
    for key,value in study.best_params.items():
        print(f"{key}: {value}")
    print(f"Best Epoch: {study.best_trial.user_attrs['best_epoch']}")
    model = test_result("",rf"weight\{study.study_name}_best_trial.pth", pos_weight, test_dataset, study.best_params["batch_size"])
main()