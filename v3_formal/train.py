import os
import re
import torch
import torch.nn as nn
import bitsandbytes as bnb
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import signal
import sys

# 导入自定义模块
from dataset import CasiaWebFaceDataset
from model import DINOv2LoRAFaceDetector

# 设置绘图后端，防止 SSH 远程环境报错
plt.switch_backend('agg')

# --- 配置参数 ---
MODEL_PATH = "./dinov2-giant"
SAVE_EVERY_N_EPOCHS = 5
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-4

class DINOv2Classifier(nn.Module):
    def __init__(self, model_path, num_classes, r=16):
        super().__init__()
        # 加载 LoRA 微调的骨干网络
        base = DINOv2LoRAFaceDetector(model_name=model_path, r=r)
        self.backbone = base.backbone
        # Giant 维度为 1536
        self.classifier = nn.Linear(1536, num_classes)

    def forward(self, x):
        outputs = self.backbone(x)
        # 兼容不同返回格式（dict 或 Tensor）
        if isinstance(outputs, dict):
            feat = outputs["last_hidden_state"][:, 0, :]
        else:
            feat = outputs[:, 0, :]
        return self.classifier(feat)

def get_next_train_dir(base_path="./output"):
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    existing_dirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d)) and d.startswith("train_")]
    max_num = 0
    for d in existing_dirs:
        match = re.search(r'train_(\d+)', d)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return os.path.join(base_path, f"train_{max_num + 1}")

def save_metrics_and_plot(history, output_dir):
    """实时保存 CSV 并更新 results.png 可视化图表"""
    if not history:
        return
    
    df = pd.DataFrame(history)
    df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)

    plt.figure(figsize=(14, 6))
    
    # 1. Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(df['epoch'], df['train_loss'], color='tab:blue', label='Train Loss', linewidth=2)
    plt.title("Training Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # 2. Accuracy 曲线
    plt.subplot(1, 2, 2)
    plt.plot(df['epoch'], df['train_acc'], color='tab:green', label='Train Acc', linewidth=2)
    plt.plot(df['epoch'], df['val_acc'], color='tab:red', label='Val Acc', linewidth=2)
    plt.title("Accuracy Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "results.png"))
    plt.close() # 释放内存

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = get_next_train_dir("./output")
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. 数据增强与加载 ---
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 设定：500个人，每人10张图
    full_dataset = CasiaWebFaceDataset(
        root_dir="/home/troy/BR/code/data/faces_webface_112x112",
        num_identities=250,
        images_per_identity=20,
        transform=None 
    )
    
    # 划分训练/验证集并应用 transform
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    # 注入 transform
    train_data.dataset.transform = train_transform
    val_data.dataset.transform = val_transform

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # --- 2. 模型与优化器初始化 ---
    model = DINOv2Classifier(MODEL_PATH, num_classes=full_dataset.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    # 仅优化 LoRA 参数和分类头
    optimizer = bnb.optim.AdamW8bit(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler('cuda')

    # --- 3. 训练循环 ---
    history = []
    print(f"\n🚀 训练启动！结果将保存至: {output_dir}")
    
    # 优雅退出处理 (Ctrl+C 也会保存当前结果)
    def signal_handler(sig, frame):
        print("\n检测到中断请求，正在保存当前结果并退出...")
        save_metrics_and_plot(history, output_dir)
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    for epoch in range(EPOCHS):
        model.train()
        train_loss, correct_train = 0, 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            correct_train += (logits.argmax(dim=1) == labels).sum().item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        # 验证阶段
        model.eval()
        correct_val = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                correct_val += (outputs.argmax(dim=1) == labels).sum().item()
        
        # 记录指标
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": train_loss / len(train_loader),
            "train_acc": correct_train / train_size,
            "val_acc": correct_val / val_size
        }
        history.append(epoch_metrics)
        print(f"[*] Epoch {epoch+1}: Loss {epoch_metrics['train_loss']:.4f} | "
              f"Train Acc {epoch_metrics['train_acc']:.4f} | Val Acc {epoch_metrics['val_acc']:.4f}")

        # --- 实时更新可视化数据 ---
        save_metrics_and_plot(history, output_dir)

        # --- 定期存档权重 ---
        if (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0:
            ckpt_path = os.path.join(output_dir, f"checkpoint_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), ckpt_path)
            # 同时保留一个最新的
            torch.save(model.state_dict(), os.path.join(output_dir, "latest_model.pth"))
            print(f">>> 已保存权重至: {ckpt_path}")

    print(f"\n✨ 训练圆满结束！最终结果见: {output_dir}")

if __name__ == "__main__":
    train()