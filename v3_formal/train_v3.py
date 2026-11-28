import os
import numpy as np

# 修复 NumPy 与 MXNet 兼容性问题
if not hasattr(np, 'bool'): np.bool = bool
if not hasattr(np, 'int'): np.int = int
if not hasattr(np, 'float'): np.float = float

import torch
import torch.nn as nn
import bitsandbytes as bnb
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt

# 导入自定义模块
from dataset import CasiaWebFaceDataset
from model_v3 import DINOv3LoRAClassifier

# --- 核心配置 ---
MODEL_PATH = "./dinov3-vith" # 文件夹名称已更新
DATA_ROOT = "./data/faces_webface_112x112"
OUTPUT_DIR = "./output/v3_train"
BATCH_SIZE = 1       # 6GB 显存建议设为 1
GRAD_ACCUM = 32       # 梯度累加，等效 batch_size = 32
LR = 2e-6
EPOCHS = 10
IMG_SIZE = 224        # 降低分辨率以节省显存 (必须是 14 的倍数)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 数据准备
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("正在加载 CASIA-WebFace 数据集...")
    full_dataset = CasiaWebFaceDataset(
        root_dir=DATA_ROOT,
        num_identities=500,      # 训练 500 类人脸
        images_per_identity=20,
        transform=transform
    )

    # 划分训练/验证
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 2. 模型初始化
    model = DINOv3LoRAClassifier(MODEL_PATH, num_classes=full_dataset.num_classes).to(device)
    
    # 开启梯度检查点 (省显存的关键)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')

    # 3. 训练循环
    history = []
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        optimizer.zero_grad()

        for i, (imgs, labels) in enumerate(loop):
            imgs, labels = imgs.to(device), labels.to(device)
            
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss = criterion(logits, labels)
                loss = loss / GRAD_ACCUM
            
            scaler.scale(loss).backward()
            
            if (i + 1) % GRAD_ACCUM == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_loss += loss.item() * GRAD_ACCUM
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            loop.set_postfix(loss=f"{loss.item()*GRAD_ACCUM:.4f}", acc=f"{correct/total:.4f}")

        # 验证
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                val_correct += (outputs.argmax(1) == labels).sum().item()
        
        val_acc = val_correct / val_size
        print(f"[*] Epoch {epoch+1} 完成 | Val Acc: {val_acc:.4f}")
        history.append({"epoch": epoch+1, "val_acc": val_acc})

    # 保存结果
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "dinov3_lora_final.pth"))
    print(f"训练完成，模型已保存至 {OUTPUT_DIR}")

if __name__ == "__main__":
    train()
