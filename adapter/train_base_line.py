from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# --- 科学计算和绘图库 ---
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE

# --- 路径设置 ---
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(WORKSPACE_ROOT))

# --- 项目内部模块导入 ---
# 注意：这里我们移除了 Adapter 相关的导入，但需要导入基础的 ViT 模型定义
# 假设你的 lora.dinov3_vith16plus 文件中包含 Dinov3ViT 类定义
# 如果类名不同，请根据实际情况修改（例如 VisionTransformer 等）
from lora.dinov3_vith16plus import Dinov3ViTConfig, Dinov3ViTH16Plus 

from adapter_s.socofing_dataset import (
    group_split_by_subject,
    save_split_json,
    scan_socofing,
    split_within_subject,
    SocofingDataset,
    SocofingSample,
)

# --- 常量定义 ---
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --- 辅助函数 ---

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def build_transforms(img_size: int, *, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def stratified_sample(samples: List[SocofingSample], ratio: float) -> List[SocofingSample]:
    if ratio >= 1.0:
        return samples
    grouped = defaultdict(list)
    for s in samples:
        grouped[s.label].append(s)
    new_samples = []
    for label in grouped:
        cls_list = grouped[label]
        random.shuffle(cls_list)
        num = max(1, int(len(cls_list) * ratio))
        new_samples.extend(cls_list[:num])
    return new_samples

# --- [新增] Baseline 模型类 ---

class BaselineDinov3Classifier(nn.Module):
    """
    Baseline 模型：冻结的 DINOv3 Backbone + 可训练的 Linear Head
    """
    def __init__(self, dinov3_cfg: Dinov3ViTConfig, num_classes: int, dinov3_pth: str):
        super().__init__()
        # 1. 初始化 Backbone
        self.backbone = Dinov3ViTH16Plus(dinov3_cfg)
        
        # 2. 加载预训练权重
        self._load_pretrained(dinov3_pth)
        
        # 3. 冻结 Backbone 所有参数
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # 4. 定义分类头 (Linear Probe)
        # 获取 Backbone 的输出维度 (通常是 embed_dim)
        embed_dim = dinov3_cfg.embed_dim
        self.head = nn.Linear(embed_dim, num_classes)
        
        # 初始化分类头权重
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _load_pretrained(self, pth_path: str):
        print(f"Loading DINOv3 weights from {pth_path}...")
        state_dict = torch.load(pth_path, map_location="cpu")
        
        # 处理可能的 key 前缀（适配常见的 DINO/ViT 权重格式）
        if "model" in state_dict:
            state_dict = state_dict["model"]
        elif "teacher" in state_dict:
            state_dict = state_dict["teacher"]
        
        # 移除可能的 module. 前缀
        clean_state_dict = {}
        for k, v in state_dict.items():
            k = k.replace("module.", "")
            clean_state_dict[k] = v
            
        msg = self.backbone.load_state_dict(clean_state_dict, strict=False)
        print(f"Weights loaded. Missing keys: {len(msg.missing_keys)}, Unexpected keys: {len(msg.unexpected_keys)}")

    def forward(self, x):
        # 提取特征
        features = self.backbone(x)
        # 如果 backbone 输出的是 sequence (B, N, D)，取 CLS token 或平均池化
        # 假设 Dinov3ViT 的 forward 直接返回了 pooled features 或者 CLS token
        # 如果不是，通常需要 features[:, 0]
        if isinstance(features, tuple):
             features = features[0]
             
        # 分类
        logits = self.head(features)
        return logits

# --- 评估函数 ---

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    *,
    max_batches: int = 0,
    return_features: bool = False
) -> Dict[str, Any]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()

    all_preds = []
    all_labels = []
    all_probs = []
    all_logits = []

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        logits = model(images)
        loss = ce(logits, labels)
        
        loss_sum += float(loss.item()) * images.size(0)
        
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        
        correct += int((preds == labels).sum().item())
        total += int(images.size(0))

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        
        if return_features:
            all_probs.append(probs.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

        if max_batches and batch_idx >= max_batches:
            break
    
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    macro_f1 = f1_score(y_true, y_pred, average='macro')

    metrics = {
        "loss": loss_sum / max(1, total),
        "acc1": correct / max(1, total),
        "macro_f1": macro_f1
    }

    if return_features:
        metrics["y_true"] = y_true
        metrics["y_probs"] = np.concatenate(all_probs)
        metrics["features"] = np.concatenate(all_logits)
        metrics["num_classes"] = num_classes

    return metrics

# --- 绘图函数 (保持不变) ---

def _plot_training_curves(history: list[Dict[str, float]], out_path: Path) -> None:
    if not history: return
    epochs = [int(h["epoch"]) for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["test_loss"] for h in history], label="Test")
    axes[0].set_title("Loss"); axes[0].legend()
    
    axes[1].plot(epochs, [h["train_acc1"] for h in history], label="Train")
    axes[1].plot(epochs, [h["test_acc1"] for h in history], label="Test")
    axes[1].set_title("Top-1 Accuracy"); axes[1].legend()

    axes[2].plot(epochs, [h["test_macro_f1"] for h in history], label="Test Macro-F1", color='green')
    axes[2].set_title("Macro-F1 Score"); axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def _plot_roc_curve(y_true: np.ndarray, y_probs: np.ndarray, num_classes: int, out_path: Path) -> None:
    try:
        y_true_bin = label_binarize(y_true, classes=range(num_classes))
        fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
        roc_auc_micro = auc(fpr_micro, tpr_micro)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr_micro, tpr_micro,
                 label=f'Micro-average ROC (AUC = {roc_auc_micro:0.4f})',
                 color='deeppink', linestyle=':', linewidth=4)
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Multi-class ROC')
        plt.legend(loc="lower right")
        plt.savefig(out_path)
        plt.close()
    except Exception as e:
        print(f"Warning: Failed to plot ROC curve: {e}")

def _plot_tsne(features: np.ndarray, labels: np.ndarray, out_path: Path, max_samples: int = 2000) -> None:
    print("Computing t-SNE (this may take a while)...")
    try:
        if len(features) > max_samples:
            indices = np.random.choice(len(features), max_samples, replace=False)
            features_subset = features[indices]
            labels_subset = labels[indices]
        else:
            features_subset = features
            labels_subset = labels

        tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
        X_embedded = tsne.fit_transform(features_subset)

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=labels_subset, cmap='Spectral', s=10, alpha=0.7)
        if len(np.unique(labels_subset)) <= 20:
            plt.colorbar(scatter, label='Class ID')
        else:
            plt.colorbar(scatter, label='Class ID (sampled)')
        plt.title(f"t-SNE Visualization (Sampled {len(features_subset)} points)")
        plt.savefig(out_path)
        plt.close()
    except Exception as e:
        print(f"Warning: Failed to plot t-SNE: {e}")

def _load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))

def _next_run_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0
    for p in base_dir.iterdir():
        if not p.is_dir(): continue
        name = p.name
        if not name.startswith("train_baseline_lfw"): continue # 修改文件夹前缀以便区分
        suffix = name[14:] # len("train_baseline_lfw")
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return base_dir / f"train_baseline_lfw{max_idx + 1}"

# --- 主函数 ---

def main() -> None:
    # 1. 参数解析
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default="")
    pre.add_argument("--write_default_config", type=str, default="")
    pre_args, _ = pre.parse_known_args()

    if (not pre_args.config) and (not pre_args.write_default_config) and len(sys.argv) == 1:
        cfg_dir = SCRIPT_DIR / "configs"
        candidates = sorted(cfg_dir.glob("*.json")) if cfg_dir.exists() else []
        if candidates: pre_args.config = str(candidates[0])

    defaults: Dict[str, Any] = {}
    if pre_args.config: defaults = _load_json(pre_args.config)

    if pre_args.write_default_config:
        print("Write config skipped.")
        return

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--data_root", type=str, default=defaults.get("data_root", ""))
    ap.add_argument("--dinov3_pth", type=str, default=defaults.get("dinov3_pth", ""))
    ap.add_argument("--output_dir", type=str, default=defaults.get("output_dir", ""))
    ap.add_argument("--task", type=str, default=defaults.get("task", "identity"))
    ap.add_argument("--identity_source", type=str, default=defaults.get("identity_source", "real"))
    ap.add_argument("--img_size", type=int, default=int(defaults.get("img_size", 224)))
    ap.add_argument("--batch_size", type=int, default=int(defaults.get("batch_size", 32)))
    ap.add_argument("--num_workers", type=int, default=int(defaults.get("num_workers", 4)))
    ap.add_argument("--epochs", type=int, default=int(defaults.get("epochs", 10)))
    ap.add_argument("--lr", type=float, default=float(defaults.get("lr", 1e-3))) # Linear Probe 通常需要稍大的 LR
    ap.add_argument("--weight_decay", type=float, default=float(defaults.get("weight_decay", 0.05)))
    ap.add_argument("--seed", type=int, default=int(defaults.get("seed", 42)))
    ap.add_argument("--test_ratio", type=float, default=float(defaults.get("test_ratio", 0.2)))
    ap.add_argument("--amp", action="store_true", default=bool(defaults.get("amp", False)))
    ap.add_argument("--device", type=str, default=str(defaults.get("device", "cuda")))
    ap.add_argument("--save_best", action="store_true", default=bool(defaults.get("save_best", False)))
    ap.add_argument("--max_train_steps", type=int, default=int(defaults.get("max_train_steps", 0)))
    ap.add_argument("--max_test_batches", type=int, default=int(defaults.get("max_test_batches", 0)))
    ap.add_argument("--plot", action="store_true", default=bool(defaults.get("plot", True)))
    ap.add_argument("--save_split", action="store_true", default=bool(defaults.get("save_split", True)))
    ap.add_argument("--data_usage", type=float, default=float(defaults.get("data_usage", 0.1)))

    # 保留参数以兼容命令行，但不实际使用
    ap.add_argument("--adapter_dim", type=int, default=64, help="Ignored in baseline")
    ap.add_argument("--adapter_dropout", type=float, default=0.0, help="Ignored in baseline")

    args = ap.parse_args()

    if not args.data_root or not args.dinov3_pth or not args.output_dir:
        raise SystemExit("Missing required args: --data_root, --dinov3_pth, --output_dir")

    base_out_dir = Path(args.output_dir)
    out_dir = _next_run_dir(base_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    # 2. 数据扫描与划分 (与 Adapter 代码保持一致)
    print(f"Scanning SOCOFing for task: {args.task}...")
    if args.task in {"binary", "difficulty4"}:
        samples, class_names = scan_socofing(args.data_root, task=args.task)
        train_samples, test_samples = group_split_by_subject(samples, test_ratio=args.test_ratio, seed=args.seed)
    else:
        raw_samples, _ = scan_socofing(args.data_root, task="difficulty4")
        if args.identity_source == "real":
            raw_samples = [s for s in raw_samples if s.difficulty == "real"]
        subjects = sorted({s.subject_id for s in raw_samples})
        subject_to_label = {sid: i for i, sid in enumerate(subjects)}
        samples = [
            SocofingSample(s.path, subject_to_label[s.subject_id], s.subject_id, s.difficulty, s.alteration_type)
            for s in raw_samples
        ]
        class_names = [str(sid) for sid in subjects]
        print(f"Identity task: {len(subjects)} classes found.")
        train_samples, test_samples = split_within_subject(samples, test_ratio=args.test_ratio, seed=args.seed)

    # 3. 分层采样
    if args.data_usage < 1.0:
        print(f"Applying stratified sampling: using {args.data_usage * 100:.1f}% of data...")
        train_samples = stratified_sample(train_samples, args.data_usage)
        test_samples = stratified_sample(test_samples, args.data_usage)

    if args.save_split:
        save_split_json(out_dir / "split.json", train=train_samples, test=test_samples, class_names=class_names)

    (out_dir / "run_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. 构建 DataLoader
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    
    train_loader = DataLoader(
        SocofingDataset(train_samples, transform=build_transforms(args.img_size, train=True)),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        SocofingDataset(test_samples, transform=build_transforms(args.img_size, train=False)),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    # 5. 模型构建 (使用 Baseline 类)
    print("Building Baseline Model (Frozen Backbone + Linear Head)...")
    dinov3_cfg = Dinov3ViTConfig(img_size=args.img_size)
    
    # 确保 dinov3_pth 存在
    if not Path(args.dinov3_pth).exists():
        print(f"Warning: DINOv3 path {args.dinov3_pth} does not exist. Please check.")

    # 初始化 Baseline 模型
    model = BaselineDinov3Classifier(dinov3_cfg, num_classes=len(class_names), dinov3_pth=args.dinov3_pth)
    model.to(device)

    # 仅优化 head 的参数
    # model.head.parameters() 或者 过滤 requires_grad=True 的参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable_params)} tensors (Head only)")
    
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    history: list[Dict[str, float]] = []

    # 6. 训练循环
    print("Start Training Baseline...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        total = 0
        correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for step, (img, lbl) in enumerate(pbar, 1):
            img, lbl = img.to(device, non_blocking=True), lbl.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(img)
                loss = ce(logits, lbl)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = img.size(0)
            loss_sum += loss.item() * bs
            correct += (logits.argmax(1) == lbl).sum().item()
            total += bs
            pbar.set_postfix({"loss": f"{loss_sum/total:.4f}", "acc": f"{correct/total:.4f}"})
            
            if args.max_train_steps and step >= args.max_train_steps: break
        
        metrics = evaluate(model, test_loader, device, num_classes=len(class_names), max_batches=args.max_test_batches)
        
        train_loss = loss_sum / max(1, total)
        train_acc = correct / max(1, total)
        
        history.append({
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_acc1": train_acc,
            "test_loss": metrics["loss"],
            "test_acc1": metrics["acc1"],
            "test_macro_f1": metrics["macro_f1"]
        })
        
        if args.plot:
            _plot_training_curves(history, out_dir / "curves.png")
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        # 保存简化版的 checkpoint
        ckpt = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "metrics": metrics,
            "class_names": class_names
        }
        torch.save(ckpt, out_dir / "last.pth")
        
        if args.save_best and metrics["acc1"] > best_acc:
            best_acc = metrics["acc1"]
            torch.save(ckpt, out_dir / "best.pth")
            
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
              f"Test Loss={metrics['loss']:.4f} Acc={metrics['acc1']:.4f} F1={metrics['macro_f1']:.4f}")

    # 7. 最终评估
    print("Running final evaluation for visualization (ROC & t-SNE)...")
    final_metrics = evaluate(model, test_loader, device, num_classes=len(class_names), 
                             max_batches=args.max_test_batches, return_features=True)
    
    if args.plot:
        _plot_tsne(final_metrics["features"], final_metrics["y_true"], out_dir / "tsne_visualization.png")
        _plot_roc_curve(final_metrics["y_true"], final_metrics["y_probs"], 
                        num_classes=len(class_names), out_path=out_dir / "roc_curve.png")

    print(f"Baseline training done! Results saved to {out_dir}")

if __name__ == "__main__":
    main()