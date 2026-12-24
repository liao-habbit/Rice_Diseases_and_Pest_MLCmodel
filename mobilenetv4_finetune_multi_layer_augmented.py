from function_library import *
from PartialConv2d import *
import numpy as np
import optuna
from shintai import augmented_train_dataset, valid_dataset, test_dataset, aug_pos_weight
from sklearn.metrics import f1_score
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


max_epochs = 50
patience = 10

def objective(trial, train_dataset, valid_dataset):
    # 要搜尋的超參數
    lr = trial.suggest_float("lr",1e-6,1e-1,log=True)
    weight_decay = trial.suggest_float("weight_decay",1e-5,1e-1,log=True)
    batch_size = trial.suggest_categorical("batch_size",[8, 16, 32, 64])
    
    # 輸入資料與分類器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    model = build_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=True,num_classes=13).to(device)

    uir_names = [n for n, m in model.named_modules()if m.__class__.__name__ == "UniversalInvertedResidual"]
    for param in model.parameters():
        param.requires_grad = False
    for n in uir_names:
        trainable = trial.suggest_categorical(f"{n}",[False,True])
        for param in model.get_submodule(n).parameters():
            param.requires_grad = trainable
    if trial.suggest_categorical("unfreeze_blocks4", [False, True]):
        model.m.blocks[-1].requires_grad_(True)
    for part in (model.m.conv_head, model.m.norm_head, model.m.classifier):
        for p in part.parameters():
            p.requires_grad = True
    trainable_params = [param for param in model.parameters() if param.requires_grad]

    # 建立優化器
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
                torch.save(model.state_dict(),  rf"weight\{trial.study.study_name}_best_trial.pth")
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
        study_name="mobilenetv4_conv_medium_study_finetune_part_of_conv_block_augmented(20261223)_best_trial",
        storage="sqlite:///database/mobilenetv4_study2.db",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10
         ),
         load_if_exists= True
    )
    study.optimize(lambda trial: objective(trial, augmented_train_dataset, valid_dataset), n_trials=50)
    print("Best Trial:")
    print(f"Macro-F1: {study.best_value:.4f}")
    print("Best Parameters:")
    for key,value in study.best_params.items():
        print(f"{key}: {value}")
    print(f"Best Epoch: {study.best_trial.user_attrs['best_epoch']}")
    model = test_result_augmented("mobilenetv4_conv_medium.e500_r224_in1k", rf"weight\{study.study_name}_best_trial.pth", aug_pos_weight, test_dataset, study.best_params["batch_size"])
    return model, study

# model, study = main()
# study = optuna.load_study(study_name = "mobilenetv4_conv_medium_study_finetune_part_of_conv_block_augmented(20261223)_best_trial", 
#                           storage = "sqlite:///database/mobilenetv4_study2.db")
# test_result_augmented("mobilenetv4_conv_medium.e500_r224_in1k", rf"weight\{study.study_name}_best_trial.pth", aug_pos_weight, test_dataset, study.best_params["batch_size"])
# show_grad_cam_result_augmented("mobilenetv4_conv_medium.e500_r224_in1k",  rf"weight\{study.study_name}_best_trial.pth", test_dataset, num = 1)



