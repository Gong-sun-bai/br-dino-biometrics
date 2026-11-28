
import logging
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import bitsandbytes as bnb
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from torchvision import transforms
from tqdm import tqdm
import matplotlib
# 强制使用 Agg 后端，不依赖 GUI 界面，直接生成图片文件
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import pandas as pd              # 新增
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from dino_finetune import DINOEncoderLoRA
from dino_finetune.data import CasiaWebFaceDataset

# 修复 NumPy 兼容性补丁（防止 MXNet/NumPy 报错）
import numpy as np
if not hasattr(np, 'bool'): np.bool = bool
if not hasattr(np, 'int'): np.int = int
if not hasattr(np, 'float'): np.float = float

def save_plots_and_table(metrics: dict, exp_name: str, output_dir: str):
    """生成 Loss/Acc 曲线图并保存 CSV 表格数据"""
    os.makedirs(output_dir, exist_ok=True)
    epochs = range(1, len(metrics["train_loss"]) + 1)
    
    # 1. 绘制 Loss 曲线
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, metrics["train_loss"], 'b-', label='Train Loss')
    if metrics["val_loss"]:
        # 验证可能不是每轮都做，这里处理长度对齐
        v_epochs = range(1, len(metrics["val_loss"]) + 1)
        plt.plot(v_epochs, metrics["val_loss"], 'r-', label='Val Loss')
    plt.title(f'{exp_name} - Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"{exp_name}_loss.png"))
    plt.close()

    # 2. 绘制 Accuracy 曲线
    if metrics["val_acc"]:
        plt.figure(figsize=(10, 5))
        # 如果有训练准确率也可以加上，目前代码中主要记录了 val_acc
        v_epochs = range(1, len(metrics["val_acc"]) + 1)
        plt.plot(v_epochs, metrics["val_acc"], 'g-', label='Val Accuracy')
        plt.title(f'{exp_name} - Accuracy Comparison')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"{exp_name}_accuracy.png"))
        plt.close()

    # 3. 保存 CSV 表格
    # 确保所有列表长度一致以创建 DataFrame
    max_len = len(metrics["train_loss"])
    data_for_df = {"epoch": list(epochs), "train_loss": metrics["train_loss"]}
    if len(metrics["val_loss"]) == max_len:
        data_for_df["val_loss"] = metrics["val_loss"]
        data_for_df["val_acc"] = metrics["val_acc"]
    
    df = pd.DataFrame.from_dict(data_for_df, orient='index').transpose()
    df.to_csv(os.path.join(output_dir, f"{exp_name}_metrics.csv"), index=False)

def finetune_dino(config: argparse.Namespace, encoder: nn.Module):
    # 1. 确保图像尺寸能被 Patch Size 整除
    patch_size = getattr(encoder, "patch_size", 16)
    h, w = config.img_dim
    if h % patch_size != 0 or w % patch_size != 0:
        new_h = h - (h % patch_size)
        new_w = w - (w % patch_size)
        logging.info(f"调整输入尺寸: ({h}, {w}) -> ({new_h}, {new_w})")
        config.img_dim = (new_h, new_w)

    # 2. 数据准备与分层划分 (Stratified Split)
    transform = transforms.Compose([
        transforms.Resize(config.img_dim),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    logging.info(f"正在加载数据集: {config.data_root}")
    full_dataset = CasiaWebFaceDataset(
        root_dir=config.data_root, 
        num_identities=1000,
        images_per_identity=20,
        transform=transform
    )
    config.n_classes = full_dataset.num_classes

    # --- 核心修改：确保每个 ID 都在训练集中 ---
    train_indices = []
    val_indices = []
    num_per_id = 20  # 每个人的总图片数
    train_per_id = int(0.8 * num_per_id) # 每人取 16 张训练

    for i in range(config.n_classes):
        start_idx = i * num_per_id
        end_idx = (i + 1) * num_per_id
        indices = list(range(start_idx, end_idx))
        
        # 每个人内部划分，保证类别覆盖
        train_indices.extend(indices[:train_per_id])
        val_indices.extend(indices[train_per_id:])

    train_data = Subset(full_dataset, train_indices)
    val_data = Subset(full_dataset, val_indices)
    
    # 明确定义 size 变量，防止后续报错
    train_size = len(train_data)
    val_size = len(val_data)

    logging.info(f"数据集划分完成: 训练集 {train_size} 张, 验证集 {val_size} 张 (每类 16/4 比例)")

    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, num_workers=4)

    # 3. 初始化模型 (DINO + LoRA)
    dino_lora = DINOEncoderLoRA(
        encoder=encoder,
        r=config.r,
        emb_dim=config.emb_dim,
        n_classes=config.n_classes,
        img_dim=config.img_dim,
        use_lora=config.use_lora,
        use_fpn=False, # 分类任务关闭 FPN
    ).cuda()

    if config.lora_weights:
        logging.info(f"加载权重: {config.lora_weights}")
        dino_lora.load_parameters(config.lora_weights)

    # 4. 优化器、损失函数 (CrossEntropy)
    criterion = nn.CrossEntropyLoss().cuda()
    # 仅优化 LoRA 参数和 Decoder(线性分类层)
    optimizer = bnb.optim.AdamW8bit(dino_lora.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    scaler = torch.amp.GradScaler('cuda')
    grad_accum = 32 # 梯度累加

    # 学习率调度器
    warmup_sched = LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / config.warmup_epochs))
    cos_sched = CosineAnnealingLR(optimizer, T_max=config.epochs - config.warmup_epochs, eta_min=config.min_lr)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cos_sched], milestones=[config.warmup_epochs])
    
    metrics = {"train_loss": [], "val_loss": [], "val_acc": []}

    # 5. 训练循环
    for epoch in range(config.epochs):
        dino_lora.train()
        running_loss = 0.0
        
        optimizer.zero_grad()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")

        for i, (images, labels) in enumerate(loop):
            images, labels = images.cuda(), labels.cuda()

            with torch.amp.autocast('cuda'):
                # DINOEncoderLoRA 内部包含线性分类层，直接输出 logits
                logits = dino_lora(images)
                loss = criterion(logits, labels) / grad_accum 
            
            scaler.scale(loss).backward()
            
            if (i + 1) % grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            running_loss += loss.item() * grad_accum
            loop.set_postfix(loss=f"{running_loss/(i+1):.4f}")
    
        scheduler.step()
        metrics["train_loss"].append(running_loss / len(train_loader))

        # 6. 验证环节
        dino_lora.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.cuda(), labels.cuda()
                with torch.amp.autocast('cuda'):
                    logits = dino_lora(images)
                    loss = criterion(logits, labels)
                
                val_loss += loss.item()
                val_correct += (logits.argmax(1) == labels).sum().item()
        
        # 使用定义的 val_size 计算准确率
        curr_acc = val_correct / val_size
        metrics["val_loss"].append(val_loss / len(val_loader))
        metrics["val_acc"].append(curr_acc)

        logging.info(f"[*] Epoch {epoch+1} | Train Loss: {metrics['train_loss'][-1]:.4f} | Val Acc: {curr_acc:.4f}")

        # 定期保存与画图
        if (epoch + 1) % 5 == 0 or (epoch + 1) == config.epochs:
            save_path = f"output/{config.exp_name}_e{epoch+1}.pt"
            dino_lora.save_parameters(save_path)
            # 调用您之前的画图函数
            save_plots_and_table(metrics, config.exp_name, "output")

    logging.info("训练完成。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment Configuration")
    parser.add_argument(
        "--exp_name",
        type=str,
        default="lora",
        help="Experiment name",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug by visualizing some of the outputs to file for a sanity check",
    )
    parser.add_argument(
        "--r",
        type=int,
        default=3,
        help="loRA rank parameter r",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="huge",
        help="DINOv2, DINOv3 backbone parameter [small, base, large, giant,huge]",
    )
    parser.add_argument(
        "--dino_type",
        type=str,
        default="dinov3",
        help="Either [dinov2, dinov3], defaults to DINOv3",
    )
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="Use Low-Rank Adaptation (LoRA) to finetune",
    )
    parser.add_argument(
        "--use_fpn",
        action="store_true",
        help="Use the FPN decoder for finetuning",
    )
    parser.add_argument(
        "--img_dim",
        type=int,
        nargs=2,
        default=(112, 112),
        help="Image dimensions (height width)",
    )
    parser.add_argument(
        "--lora_weights",
        type=str,
        default=None,
        help="Load the LoRA weights from file location",
    )

    # Training parameters
    parser.add_argument(
        "--data_root",
        type=str,
        default="/home/troy/BR/code/data/faces_webface_112x112",
        help="Root directory of the dataset",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=3,
        help="Number of epochs of the training epochs for which we do a warm-up.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=3e-5,
        help="lowest learning rate for the scheduler"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-2,
        help="The weight decay parameter",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Finetuning batch size",
    )
    config = parser.parse_args()

    # Model configuration
    config.patch_size = 16 if config.dino_type == "dinov3" else 14
    backbones = {
        "small": f"{config.dino_type}_vits{config.patch_size}{'_reg' if config.dino_type == 'dinov2' else ''}",
        "base": f"{config.dino_type}_vitb{config.patch_size}{'_reg' if config.dino_type == 'dinov2' else ''}",
        "large": f"{config.dino_type}_vitl{config.patch_size}{'_reg' if config.dino_type == 'dinov2' else ''}",
        "giant": f"{config.dino_type}_vitg{config.patch_size}{'_reg' if config.dino_type == 'dinov2' else ''}",
        "huge": f"{config.dino_type}_vith{config.patch_size}{'plus' if config.dino_type == 'dinov3' else ''}{'_reg' if config.dino_type == 'dinov2' else ''}",
    }

    # 1. 确定本地权重路径（您可以根据需要将其加入 argparse 参数）
    local_weights_path = "/home/troy/BR/code/dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"

    # 2. 这里的 REPO_DIR 是指您克隆的 dinov3 官方源码仓库的本地路径
    # DINOv3 的官方 README 建议使用 source='local' 加载
    REPO_DIR = "/home/troy/BR/code/dinov3" # 请确保这是你克隆的官方代码目录

    if config.dino_type == "dinov3" and os.path.exists(local_weights_path):
        # 使用 torch.hub.load 从本地仓库代码加载，并手动指定 weights 路径
        encoder = torch.hub.load(
            REPO_DIR, 
            backbones[config.size], 
            source='local', 
            weights=local_weights_path
        ).cuda()
    else:
        # 回退到原有的 Hub 加载方式
        encoder = torch.hub.load(
            repo_or_dir=f"facebookresearch/{config.dino_type}",
            model=backbones[config.size],
        ).cuda()

    config.emb_dim = encoder.num_features

    if config.img_dim[0] % config.patch_size != 0 or config.img_dim[1] % config.patch_size != 0:
        logging.info(f"The image size ({config.img_dim}) should be divisible "
            f"by the patch size {config.patch_size}.")
        # subtract the difference from image size and set a new size.
        config.img_dim = (config.img_dim[0] - config.img_dim[0] % config.patch_size,
                          config.img_dim[1] - config.img_dim[1] % config.patch_size)
        logging.info(f"The image size is lowered to ({config.img_dim}).")
    finetune_dino(config, encoder)



