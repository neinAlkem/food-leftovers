#================================================================================================================#
#   Training script for Mask R-CNN with K-fold cross-validation.

#   This module loads the dataset, constructs Mask R-CNN models for two backbones,
#   and performs training plus validation across K folds. The best model for each
#   fold is saved, along with its metrics.
#================================================================================================================#

import os
import copy

import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset

from load_dataset import load_data
from model import get_model
from utils import get_transform
from validation import validate_model

# Training configuration
epoch_num = 20
optimizer_lr = 1e-4
device = 'cuda'
fold_split = 5
batch_size_train = 2
batch_size_val = 1
num_classes = 2
threshold_validation = 0.5

# Muat dataset dari folder "before" dan "after" dalam preprocessing.
dataset = load_data(
    'dataset/preprocess/data_before',
    'dataset/preprocess/data_after',
    transform=None
)

num_samples = len(dataset)
indices = list(range(num_samples))

# Gunakan K-Fold untuk validasi silang.
kfold = KFold(n_splits=fold_split, shuffle=True, random_state=42)


def collate_fn(batch):
    """Gabungkan batch data menjadi tuple list untuk DataLoader."""
    return tuple(zip(*batch))


os.makedirs('model/test_1', exist_ok=True)


def train_model(model, train_loader, optimizer, device, num_epochs, fold, val_loader, threshold_val=threshold_validation):
    """Latih model Mask R-CNN dan simpan hasil terbaik per fold.

    Args:
        model: Mask R-CNN model yang akan dilatih.
        train_loader: DataLoader untuk data train.
        optimizer: Optimizer untuk update bobot.
        device: Device komputasi ('cpu' atau 'cuda').
        num_epochs: Jumlah epoch latih.
        fold: Nomor fold saat ini.
        val_loader: DataLoader untuk data validasi.
        threshold_val: Threshold IoU untuk proses validasi.
    """
    model.to(device)
    best_iou = -1

    backbone_folder = f'model/test_1/{model.backbone_name}'
    os.makedirs(backbone_folder, exist_ok=True)

    df_metrics = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for imgs, targets in train_loader:
            # Kirim semua data ke device yang sama.
            imgs = [img.to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f'Fold {fold+1}, Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}')

        mean_iou, mean_box_iou = validate_model(model, val_loader, device, threshold_val)
        print(f'   Validation IoU: {mean_iou:.4f}, Box IoU: {mean_box_iou:.4f}')

        df_metrics.append({
            'Fold': fold + 1,
            'Backbone': model.backbone_name,
            'Epoch': epoch + 1,
            'Avg_Loss': avg_loss,
            'Mean_IoU': mean_iou,
            'Mean_Box_IoU': mean_box_iou,
        })

        # Simpan model terbaik berdasarkan mean IoU.
        if mean_iou > best_iou:
            best_iou = mean_iou
            save_path = f'{backbone_folder}/{model.backbone_name}_fold{fold+1}_best.pth'
            torch.save(model.state_dict(), save_path)
            print(f'   >>> Saved best model to {save_path}')

            pd.DataFrame(df_metrics).to_csv(
                f'{backbone_folder}/{model.backbone_name}_fold{fold+1}_metrics.csv',
                index=False,
            )


for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
    print(f'\n=========== Training Fold {fold+1} =============')

    # Buat subset data untuk train/val berdasarkan indeks fold.
    train_ds = Subset(copy.deepcopy(dataset), train_idx)
    train_ds.dataset.transform = get_transform(train=True)

    val_ds = Subset(copy.deepcopy(dataset), val_idx)
    val_ds.dataset.transform = get_transform(train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size_train,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size_val,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Latih backbone ResNet-50.
    model_r50 = get_model(num_classes=num_classes, backbone='resnet50')
    model_r50.backbone_name = 'resnet50'
    optimizer_r50 = torch.optim.AdamW(model_r50.parameters(), lr=optimizer_lr)

    train_model(
        model=model_r50,
        train_loader=train_loader,
        optimizer=optimizer_r50,
        device=device,
        num_epochs=epoch_num,
        fold=fold,
        val_loader=val_loader,
    )

    # Latih backbone ResNet-101.
    model_r101 = get_model(num_classes=num_classes, backbone='resnet101')
    model_r101.backbone_name = 'resnet101'
    optimizer_r101 = torch.optim.AdamW(model_r101.parameters(), lr=optimizer_lr)

    train_model(
        model=model_r101,
        train_loader=train_loader,
        optimizer=optimizer_r101,
        device=device,
        num_epochs=epoch_num,
        fold=fold,
        val_loader=val_loader,
    )
