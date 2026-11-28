from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import defaultdict  # 必须导入，用于分层采样

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# --- 科学计算和绘图库 ---
import numpy as np
import matplotlib
# 设置后端防止在无显示器的服务器上报错
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE

# --- 路径设置 ---
# 获取当前脚本所在目录的父目录，以便导入 adapter 和 lora 模块
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(WORKSPACE_ROOT))

# --- 项目内部模块导入 ---
# 请确保这些模块在你的文件系统中存在
from adapter_s.adapters import AdapterConfig
from adapter_s.model import AdapterTuningConfig, Dinov3AdapterClassifier
from adapter_s.socofing_dataset import (
    group_split_by_subject,
    save_split_json,
    scan_socofing,
    split_within_subject,
    SocofingDataset,
    SocofingSample,
)
from lora.dinov3_vith16plus import Dinov3ViTConfig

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
    """
    按类别（Subject ID / Label）进行分层采样。
    关键作用：即使 ratio 很小（如 0.01），也能通过 max(1, ...) 保证每个类别至少有一个样本，
    防止训练时出现 Index 越界或 ROC 计算失败。
    """
    if ratio >= 1.0:
        return samples
    
    grouped = defaultdict(list)
    # 假设 SocofingSample 对象有一个 'label' 属性
    for s in samples:
        grouped[s.label].append(s)
    
    new_samples = []
    for label in grouped:
        cls_list = grouped[label]
        # 随机打乱以保证随机性
        random.shuffle(cls_list)
        # 核心逻辑：至少保留 1 个样本
        num = max(1, int(len(cls_list) * ratio))
        new_samples.extend(cls_list[:num])
    
    return new_samples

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
    """
    评估模型。
    return_features=True 时，会返回 y_true, y_probs, features 用于绘制 ROC 和 t-SNE。
    """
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

# --- 绘图函数 ---

def _plot_training_curves(history: list[Dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    epochs = [int(h["epoch"]) for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["test_loss"] for h in history], label="Test")
    axes[0].set_title("Loss"); axes[0].legend()
    
    # Accuracy
    axes[1].plot(epochs, [h["train_acc1"] for h in history], label="Train")
    axes[1].plot(epochs, [h["test_acc1"] for h in history], label="Test")
    axes[1].set_title("Top-1 Accuracy"); axes[1].legend()

    # F1
    axes[2].plot(epochs, [h["test_macro_f1"] for h in history], label="Test Macro-F1", color='green')
    axes[2].set_title("Macro-F1 Score"); axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def _plot_roc_curve(y_true: np.ndarray, y_probs: np.ndarray, num_classes: int, out_path: Path) -> None:
    try:
        # Binarize labels for multi-class ROC
        y_true_bin = label_binarize(y_true, classes=range(num_classes))
        
        # Check if we have enough classes present in y_true to plot properly
        # if y_true_bin.shape[1] != num_classes, label_binarize might behave differently depending on version,
        # but usually providing classes=range(num_classes) forces the shape.
        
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
        # 如果类别太多，colorbar可能会很拥挤，视情况保留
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
        if not name.startswith("train"): continue
        suffix = name[5:]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return base_dir / f"train{max_idx + 1}"

# --- 主函数 ---

def main() -> None:
    # 1. 参数解析
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default="")
    pre.add_argument("--write_default_config", type=str, default="")
    pre_args, _ = pre.parse_known_args()

    if (not pre_args.config) and (not pre_args.write_default_config) and len(sys.argv) == 1:
        cfg_dir = SCRIPT_DIR / "configs"
        if cfg_dir.exists():
            preferred = sorted(cfg_dir.glob("socofing*.json"))
            candidates = preferred if preferred else sorted(cfg_dir.glob("*.json"))
            if candidates:
                pre_args.config = str(candidates[0])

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
    ap.add_argument("--lr", type=float, default=float(defaults.get("lr", 3e-4)))
    ap.add_argument("--weight_decay", type=float, default=float(defaults.get("weight_decay", 0.05)))
    ap.add_argument("--seed", type=int, default=int(defaults.get("seed", 42)))
    ap.add_argument("--test_ratio", type=float, default=float(defaults.get("test_ratio", 0.2)))
    ap.add_argument("--adapter_dim", type=int, default=int(defaults.get("adapter_dim", 64)))
    ap.add_argument("--adapter_dropout", type=float, default=float(defaults.get("adapter_dropout", 0.0)))
    ap.add_argument("--amp", action="store_true", default=bool(defaults.get("amp", False)))
    ap.add_argument("--device", type=str, default=str(defaults.get("device", "cuda")))
    ap.add_argument(
        "--cuda_device",
        type=int,
        default=int(defaults.get("cuda_device", 0)),
        help="When device=cuda, choose which GPU index to use (e.g. 0 or 1).",
    )
    ap.add_argument("--save_best", action="store_true", default=bool(defaults.get("save_best", False)))
    ap.add_argument("--max_train_steps", type=int, default=int(defaults.get("max_train_steps", 0)))
    ap.add_argument("--max_test_batches", type=int, default=int(defaults.get("max_test_batches", 0)))
    ap.add_argument("--plot", action="store_true", default=bool(defaults.get("plot", True)))
    ap.add_argument("--save_split", action="store_true", default=bool(defaults.get("save_split", True)))
    # 新增参数
    ap.add_argument("--data_usage", type=float, default=float(defaults.get("data_usage", 0.1)), 
                    help="使用数据集的比例 (0.0 ~ 1.0)")

    args = ap.parse_args()

    if not args.data_root or not args.dinov3_pth or not args.output_dir:
        raise SystemExit("Missing required args: --data_root, --dinov3_pth, --output_dir")

    base_out_dir = Path(args.output_dir)
    out_dir = _next_run_dir(base_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    # 2. 数据扫描与划分
    print(f"Scanning SOCOFing for task: {args.task}...")
    if args.task in {"binary", "difficulty4"}:
        samples, class_names = scan_socofing(args.data_root, task=args.task)
        # 简单任务按受试者划分防止泄漏，分层采样也适用
        train_samples, test_samples = group_split_by_subject(samples, test_ratio=args.test_ratio, seed=args.seed)
    else:
        # Identity Task (600类身份识别)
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
        
        # 必须使用 subject 内划分，保证每人都有数据在 Train 和 Test
        train_samples, test_samples = split_within_subject(samples, test_ratio=args.test_ratio, seed=args.seed)

    # 3. 核心：应用分层采样
    if args.data_usage < 1.0:
        print(f"Applying stratified sampling: using {args.data_usage * 100:.1f}% of data...")
        original_train_len = len(train_samples)
        original_test_len = len(test_samples)
        
        train_samples = stratified_sample(train_samples, args.data_usage)
        test_samples = stratified_sample(test_samples, args.data_usage)
        
        print(f"Train samples: {original_train_len} -> {len(train_samples)}")
        print(f"Test samples:  {original_test_len} -> {len(test_samples)}")

    if args.save_split:
        save_split_json(out_dir / "split.json", train=train_samples, test=test_samples, class_names=class_names)

    (out_dir / "run_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. 构建 DataLoader
    device_str = str(args.device)
    if device_str == "cpu":
        device = torch.device("cpu")
    elif not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU.")
        device = torch.device("cpu")
    else:
        if device_str == "cuda":
            idx = int(args.cuda_device)
            torch.cuda.set_device(idx)
            device = torch.device(f"cuda:{idx}")
        else:
            device = torch.device(device_str)
            if device.type == "cuda" and device.index is not None:
                torch.cuda.set_device(int(device.index))
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    
    train_loader = DataLoader(
        SocofingDataset(train_samples, transform=build_transforms(args.img_size, train=True)),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        SocofingDataset(test_samples, transform=build_transforms(args.img_size, train=False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 5. 模型构建
    dinov3_cfg = Dinov3ViTConfig(img_size=args.img_size)
    adapter_cfg = AdapterConfig(bottleneck_dim=args.adapter_dim, dropout=args.adapter_dropout)
    model_cfg = AdapterTuningConfig(dinov3=dinov3_cfg, adapter=adapter_cfg, num_classes=len(class_names))
    
    # 确保 dinov3_pth 存在
    if not Path(args.dinov3_pth).exists():
        print(f"Warning: DINOv3 path {args.dinov3_pth} does not exist. Please check.")

    model = Dinov3AdapterClassifier(model_cfg, dinov3_pth=args.dinov3_pth, freeze_backbone=True)
    model.to(device)

    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    history: list[Dict[str, float]] = []

    # 6. 训练循环
    print("Start Training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        total = 0
        correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for step, (img, lbl) in enumerate(pbar, 1):
            img, lbl = img.to(device, non_blocking=True), lbl.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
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
        
        # 阶段性评估 (return_features=False 以加速)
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

        ckpt = {
            "epoch": epoch,
            "model_cfg": asdict(model_cfg),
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

    # 7. 最终高级可视化
    print("Running final evaluation for visualization (ROC & t-SNE)...")
    final_metrics = evaluate(model, test_loader, device, num_classes=len(class_names), 
                             max_batches=args.max_test_batches, return_features=True)
    
    if args.plot:
        # t-SNE
        _plot_tsne(final_metrics["features"], final_metrics["y_true"], out_dir / "tsne_visualization.png")
        # ROC
        _plot_roc_curve(final_metrics["y_true"], final_metrics["y_probs"], 
                        num_classes=len(class_names), out_path=out_dir / "roc_curve.png")

    print(f"All done! Results saved to {out_dir}")

if __name__ == "__main__":
    main()