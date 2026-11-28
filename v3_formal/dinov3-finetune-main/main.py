import os
import json
import logging
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # 防止多线程 GUI 报错
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
import bitsandbytes as bnb
from tqdm import tqdm
from torchvision import transforms
from sklearn.metrics import roc_curve, auc

# 假设这些是你已有的自定义模块
from dino_finetune import DINOEncoderLoRA
from dino_finetune.data import CasiaWebFaceDataset

# 修复 NumPy 兼容性补丁（防止 MXNet/NumPy 报错）
import numpy as np
if not hasattr(np, 'bool'): np.bool = bool
if not hasattr(np, 'int'): np.int = int
if not hasattr(np, 'float'): np.float = float


# ==========================================
# 1. 核心模块：ArcFace
# ==========================================
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50):
        super(ArcMarginProduct, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m

    def forward(self, input, label):
        # 1. 归一化输入和权重
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        
        # 2. 关键修复：将 cosine 限制在 [-1+eps, 1-eps]，防止 sqrt 出现负数或 nan
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        
        # 3. 计算 phi = cos(theta + m)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * math.cos(self.m) - sine * math.sin(self.m)
        
        # 针对目标类添加 margin
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        
        return output * self.s

# ==========================================
# 2. 专业人脸识别指标评估
# ==========================================
def evaluate_face_metrics(features, labels, output_dir, exp_name, epoch):
    # 增加检测：如果 features 包含 NaN，跳过评估并记录错误
    if np.isnan(features).any():
        logging.error(f"Epoch {epoch}: 特征包含 NaN，跳过 ROC 评估。请降低学习率！")
        return {"epoch": epoch, "auc": 0, "tar_1e4": 0, "rank1": 0}
    
    """计算 ROC, AUC, TAR@FAR=1e-4, Rank-1"""
    features = F.normalize(torch.from_numpy(features))
    sim_matrix = torch.mm(features, features.t()).numpy()
    labels = np.array(labels)
    
    # 抽取 30,000 个随机对进行评估以节省时间
    n = len(labels)
    pos_sims, neg_sims = [], []
    for _ in range(30000):
        i, j = np.random.choice(n, 2, replace=False)
        if labels[i] == labels[j]: pos_sims.append(sim_matrix[i, j])
        else: neg_sims.append(sim_matrix[i, j])
    
    y_true = [1]*len(pos_sims) + [0]*len(neg_sims)
    y_score = pos_sims + neg_sims
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    # TAR @ FAR=1e-4
    tar_at_far = tpr[np.argmin(np.abs(fpr - 1e-4))]
    
    # CMC Rank-1
    np.fill_diagonal(sim_matrix, -1)
    rank1 = np.mean([labels[np.argmax(sim_matrix[i])] == labels[i] for i in range(n)])

    # 绘图
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, label=f'AUC={roc_auc:.4f}')
    plt.xscale('log'); plt.grid(True, which='both')
    plt.title(f'ROC (TAR@1e-4:{tar_at_far:.3f})'); plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.hist(pos_sims, bins=50, alpha=0.5, label='Positive', density=True)
    plt.hist(neg_sims, bins=50, alpha=0.5, label='Negative', density=True)
    plt.title(f'Rank-1: {rank1:.3f}'); plt.legend()
    
    plt.savefig(os.path.join(output_dir, f"{exp_name}_e{epoch}_eval.png"))
    plt.close()
    
    return {"epoch": epoch, "auc": roc_auc, "tar_1e4": tar_at_far, "rank1": rank1}

# ==========================================
# 3. 训练主函数
# ==========================================
def finetune_dino(config: argparse.Namespace, encoder: nn.Module):
    # 数据增强
    transform = transforms.Compose([
        transforms.Resize(config.img_dim),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 加载数据集并分层划分
    full_dataset = CasiaWebFaceDataset(root_dir=config.data_root, num_identities=1000, images_per_identity=20, transform=transform)
    config.n_classes = full_dataset.num_classes
    
    train_idx, val_idx = [], []
    for i in range(config.n_classes):
        base = i * 20
        train_idx.extend(range(base, base + 16)) # 80% 训练
        val_idx.extend(range(base + 16, base + 20)) # 20% 验证

    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=config.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(Subset(full_dataset, val_idx), batch_size=config.batch_size, shuffle=False, num_workers=4)

    # 初始化 DINO + LoRA
    # 注意：确保 DINOEncoderLoRA 内部不会改变 emb_dim
    model = DINOEncoderLoRA(
        encoder=encoder, r=config.r, emb_dim=config.emb_dim, 
        img_dim=config.img_dim, 
        use_lora=config.use_lora
    ).cuda()

    # 初始化 ArcFace (关键修复点：使用 config.emb_dim)
    metric_fc = ArcMarginProduct(config.emb_dim, config.n_classes, s=30.0, m=0.30).cuda()

    optimizer = bnb.optim.AdamW8bit(list(model.parameters()) + list(metric_fc.parameters()), lr=config.lr)
    criterion = nn.CrossEntropyLoss().cuda()
    scaler = torch.amp.GradScaler('cuda')
    
    # Scheduler
    sched = CosineAnnealingLR(optimizer, T_max=config.epochs)
    
    history = []
    best_rank1 = 0.0  # 用于跟踪最优模型

    for epoch in range(config.epochs):
        model.train(); metric_fc.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for imgs, lbs in loop:
            imgs, lbs = imgs.cuda(), lbs.cuda()
            with torch.amp.autocast('cuda'):
                # 提取特征
                features = model.get_embeddings(imgs) if hasattr(model, 'get_embeddings') else model(imgs)
                # 检查输出维度是否正确
                if features.shape[1] != config.emb_dim:
                    # 自动修复维度冲突
                    features = features[:, :config.emb_dim] if features.shape[1] > config.emb_dim else features

                logits = metric_fc(features, lbs)
                loss = criterion(logits, lbs)
            
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loop.set_postfix(loss=loss.item())

        sched.step()

#        6. 验证与专业评估
        if (epoch + 1) % 5 == 0 or (epoch + 1) == config.epochs:
            model.eval()
            all_f, all_l = [], []
            with torch.no_grad():
                for imgs, lbs in val_loader:
                    f = model.get_embeddings(imgs.cuda()) if hasattr(model, 'get_embeddings') else model(imgs.cuda())
                    all_f.append(f.cpu().numpy()); all_l.append(lbs.numpy())
            
            # 执行评估并保存图表（文件名固定，会自动覆盖旧图）
            # 注意：在 evaluate_face_metrics 内部 savefig 时不要带 epoch 后缀，或者在这里传参
            res = evaluate_face_metrics(np.concatenate(all_f), np.concatenate(all_l), "output", config.exp_name, epoch+1)
            history.append(res)

            # --- 权重保存逻辑修改 ---
            
            # A. 始终保存一份最新的权重 (Latest)
            latest_lora_path = f"output/{config.exp_name}_latest.pt"
            latest_fc_path = f"output/{config.exp_name}_metric_fc_latest.pt"
            model.save_parameters(latest_lora_path)
            torch.save(metric_fc.state_dict(), latest_fc_path)

            # B. 如果当前模型效果最好，保存一份 Best 权重
            current_rank1 = res.get("rank1", 0)
            if current_rank1 > best_rank1:
                best_rank1 = current_rank1
                best_lora_path = f"output/{config.exp_name}_best.pt"
                best_fc_path = f"output/{config.exp_name}_metric_fc_best.pt"
                model.save_parameters(best_lora_path)
                torch.save(metric_fc.state_dict(), best_fc_path)
                logging.info(f"检测到更好的模型！Rank-1: {best_rank1:.4f}，已更新 Best 权重。")

            # C. 保存 CSV (始终覆盖同一个文件，保持数据完整更新)
            csv_path = f"output/{config.exp_name}_metrics.csv"
            pd.DataFrame(history).to_csv(csv_path, index=False)

# ==========================================
# 4. 程序入口
# ==========================================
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
        default=32,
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
        default=1e-6,
        help="Learning rate",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=3e-7,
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
    logging.info(f"Model: {backbones[config.size]} | Emb Dim: {config.emb_dim}")

    if config.img_dim[0] % config.patch_size != 0 or config.img_dim[1] % config.patch_size != 0:
        logging.info(f"The image size ({config.img_dim}) should be divisible "
            f"by the patch size {config.patch_size}.")
        # subtract the difference from image size and set a new size.
        config.img_dim = (config.img_dim[0] - config.img_dim[0] % config.patch_size,
                          config.img_dim[1] - config.img_dim[1] % config.patch_size)
        logging.info(f"The image size is lowered to ({config.img_dim}).")
 

    # 执行微调
    finetune_dino(config, encoder)






