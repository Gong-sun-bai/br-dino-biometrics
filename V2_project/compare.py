import os
import torch
import torch.nn as nn
import bitsandbytes as bnb
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from dataset import CasiaWebFaceDataset
from model import DINOv2LoRAFaceDetector

plt.switch_backend('agg')

# --- 模型定义 ---

class ComparisonModel(nn.Module):
    def __init__(self, model_path, num_classes, use_lora=True, r=16):
        super().__init__()
        if use_lora:
            # 你的 LoRA 版本
            base = DINOv2LoRAFaceDetector(model_name=model_path, r=r)
            self.backbone = base.backbone
        else:
            # 纯原生 DINOv2，完全冻结
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(model_path)
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        self.classifier = nn.Linear(1536, num_classes)

    def forward(self, x):
        outputs = self.backbone(x)
        feat = outputs["last_hidden_state"][:, 0, :] if isinstance(outputs, dict) else outputs[:, 0, :]
        return self.classifier(feat)

# --- 核心训练函数 ---

def run_experiment(use_lora, train_loader, val_loader, num_classes, device, epochs=20):
    exp_name = "LoRA_FineTune" if use_lora else "Base_Linear_Probing"
    print(f"\n>>> 正在启动实验: {exp_name}")
    
    model = ComparisonModel("./dinov2-giant", num_classes, use_lora=use_lora).to(device)
    criterion = nn.CrossEntropyLoss()
    
    # 只对 requires_grad=True 的参数进行优化
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    history = []
    for epoch in range(epochs):
        model.train()
        train_loss, correct = 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"{exp_name} Epoch {epoch+1}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()

        # 验证
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                val_correct += (model(imgs).argmax(dim=1) == labels).sum().item()
        
        metrics = {
            "epoch": epoch + 1,
            "loss": train_loss / len(train_loader),
            "train_acc": correct / len(train_loader.dataset),
            "val_acc": val_correct / len(val_loader.dataset)
        }
        history.append(metrics)
        print(f"[*] {exp_name} - Val Acc: {metrics['val_acc']:.4f}")
        
    return pd.DataFrame(history)

# --- 主程序 ---

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = "./comparison_results"
    os.makedirs(output_dir, exist_ok=True)

    # 1. 统一数据加载 (确保两组实验数据完全一致)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = CasiaWebFaceDataset(
        root_dir="/home/troy/BR/code/data/faces_webface_112x112",
        num_identities=500, # 稍微减小一点规模以便快速看到结果
        images_per_identity=10,
        transform=transform
    )
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, num_workers=4)

    # 2. 运行两个对比实验

    lora_df = run_experiment(use_lora=True, train_loader=train_loader, val_loader=val_loader, 
                            num_classes=full_dataset.num_classes, device=device, epochs=1)
    
    base_df = run_experiment(use_lora=False, train_loader=train_loader, val_loader=val_loader, 
                             num_classes=full_dataset.num_classes, device=device, epochs=1)

    # 3. 绘制对比图表
    
    plt.figure(figsize=(12, 6))
    
    # 绘制准确率对比
    plt.subplot(1, 2, 1)
    plt.plot(lora_df['epoch'], lora_df['val_acc'], 'b-o', label='DINOv2 + LoRA')
    plt.plot(base_df['epoch'], base_df['val_acc'], 'r--s', label='DINOv2 (Frozen) + Linear')
    plt.title("Validation Accuracy Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # 绘制损失对比
    plt.subplot(1, 2, 2)
    plt.plot(lora_df['epoch'], lora_df['loss'], 'b-o', label='LoRA Loss')
    plt.plot(base_df['epoch'], base_df['loss'], 'r--s', label='Base Linear Loss')
    plt.title("Training Loss Comparison")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_chart.png"))
    
    # 保存数据
    lora_df.to_csv(os.path.join(output_dir, "lora_metrics.csv"), index=False)
    base_df.to_csv(os.path.join(output_dir, "base_metrics.csv"), index=False)
    
    print(f"\n对比实验完成！图表保存在 {output_dir}/comparison_chart.png")

if __name__ == "__main__":
    main()