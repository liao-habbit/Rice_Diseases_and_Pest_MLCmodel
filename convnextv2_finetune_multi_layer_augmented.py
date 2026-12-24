from function_library import *
from PartialConv2d import *
import numpy as np
import optuna
from shintai import augmented_train_dataset, valid_dataset, test_dataset, aug_pos_weight
from sklearn.metrics import f1_score
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

max_epochs = 50
patience = 10

# ---------- 建立模型 ----------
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
            
def objective(trial, train_dataset, valid_dataset):
    # 要搜尋的超參數
    lr = trial.suggest_float("lr",1e-6,1e-1,log=True)
    weight_decay = trial.suggest_float("weight_decay",1e-5,1e-1,log=True)
    batch_size = trial.suggest_categorical("batch_size",[8, 16, 32, 64])
    
    # 輸入資料與分類器
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(dataset=valid_dataset, batch_size=batch_size, shuffle=False)
    model = build_model("convnextv2_tiny.fcmae_ft_in22k_in1k", pretrained=True, num_classes=13).to(device)
    
    # 使用貝氏最佳化決定各個區塊是否進行微調 
    for param in model.parameters(): #先凍結各層梯度
        param.requires_grad = False
    for stage_idx, stage in enumerate(model.m.stages): #根據貝是最佳化解凍指定層梯的梯度
        for block_idx, block in enumerate(stage.blocks):
            trainable = trial.suggest_categorical(
                f"stage{stage_idx + 1}_block{block_idx + 1}",
                [False,True]
            )
            for param in block.parameters():
                param.requires_grad = trainable
    for param in model.m.head.parameters(): # 解凍分類器的梯度
        param.requires_grad = True
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    criterion = nn.BCEWithLogitsLoss(pos_weight = aug_pos_weight.to(device))
    best_f1 = -1
    best_epoch, no_improve = 0, 0
    completed_trials = trial.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    current_best_f1 = max((t.value for t in completed_trials if t.value is not None), default=-1)
    
    for epoch in range(max_epochs):
        model, train_loss = train_one_epoch(model, train_loader, criterion=criterion, optimizer=optimizer)
        model, valid_loss, all_preds, all_labels = validate_one_epoch(model, valid_loader = valid_loader, criterion=criterion)
        valid_f1 = f1_score(all_labels, all_preds,average="macro",zero_division= np.nan)
        scheduler.step(valid_f1)
        current_lr = optimizer.param_groups[0]["lr"]
        trial.report(valid_f1,epoch)
        if trial.should_prune(): raise optuna.TrialPruned()
        if valid_f1 > best_f1:
            best_f1, best_epoch = valid_f1, epoch + 1
            no_improve = 0
            if valid_f1 > current_best_f1:
                torch.save(model.state_dict(), rf"weight\{trial.study.study_name}_best_trial.pth")
                current_best_f1 = valid_f1
        else:
            no_improve += 1
        print(
            f"Trial {trial.number} "
            f"Epoch [{epoch+1}/{max_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Valid Loss: {valid_loss:.4f} "
            f"Macro-F1: {valid_f1:.4f} "
            f"LR: {current_lr:.2e}"
        )
        if no_improve >= patience:
            break
    trial.set_user_attr("best_epoch",best_epoch)
    return best_f1

def main():
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GPSampler(seed=42),
        study_name="convnextV2_tiny_study_finetune_part_of_conv_block_augmented(20261218)_best_trial",
        storage="sqlite:///database/convnextv2_study2.db",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10
         ),
         load_if_exists= True
    )
    study.optimize(lambda trial: objective(trial, augmented_train_dataset, valid_dataset),n_trials = 50)
    print("Best Trial:")
    print(f"Macro-F1: {study.best_value:.4f}")
    print("Best Parameters:")
    for key,value in study.best_params.items():
        print(f"{key}: {value}")
    print(f"Best Epoch: {study.best_trial.user_attrs['best_epoch']}")
    model = test_result_augmented("convnextv2_tiny.fcmae_ft_in22k_in1k", rf"weight\{study.study_name}_best_trial.pth", aug_pos_weight, test_dataset, study.best_params["batch_size"])
    return model, study

# model, study = main()
study = optuna.load_study(study_name = "convnextV2_tiny_study_finetune_part_of_conv_block_augmented(20261218)_best_trial", 
                          storage = "sqlite:///Rice_Diseases_and_Pest_MLCmodel/database/convnextv2_study2.db")
test_result_augmented("convnextv2_tiny.fcmae_ft_in22k_in1k", rf"weight\{study.study_name}_best_trial.pth", aug_pos_weight, test_dataset, study.best_params["batch_size"])
show_grad_cam_result_augmented("convnextv2_tiny.fcmae_ft_in22k_in1k",  rf"weight\{study.study_name}_best_trial.pth", test_dataset, num = 1)


