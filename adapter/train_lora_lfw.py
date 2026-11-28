from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score, roc_curve, auc, roc_auc_score
from sklearn.manifold import TSNE

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(WORKSPACE_ROOT))

from adapter_s.lfw_dataset import (
    LfwPairSample,
    LfwPairsDataset,
    balanced_subsample,
    load_lfw_pairs,
    save_pairs_split_json,
)
from lora.dinov3_vith16plus import Dinov3ViTConfig, Dinov3ViTH16Plus

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def build_transforms(img_size: int, *, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def apply_lora(backbone: Dinov3ViTH16Plus, *, r: int, alpha: int, dropout: float) -> nn.Module:
    try:
        from peft import LoraConfig, get_peft_model
    except Exception as e:
        raise RuntimeError(
            "peft is required for LoRA training. Install it in your env, e.g. `pip install peft`."
        ) from e

    for p in backbone.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=[
            "attn.qkv",
            "attn.proj",
            "mlp.w1",
            "mlp.w2",
            "mlp.w3",
        ],
    )

    return get_peft_model(backbone, lora_cfg)


class Dinov3LoRASiameseMatcher(nn.Module):
    """DINOv3 backbone + LoRA finetune + pair head for face verification."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        embed_dim: int,
        head_dropout: float,
    ):
        super().__init__()
        self.backbone = backbone
        d = int(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(float(head_dropout)),
            nn.Linear(d, 2),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_pair_features(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        a = self.forward_features(x1)
        b = self.forward_features(x2)
        return torch.cat([torch.abs(a - b), a * b], dim=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        feats = self.forward_pair_features(x1, x2)
        return self.head(feats)


@torch.no_grad()
def evaluate(
    model: Dinov3LoRASiameseMatcher,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int = 0,
    return_features: bool = False,
) -> Dict[str, Any]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()

    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_pair_feats: List[np.ndarray] = []

    for batch_idx, (img1, img2, labels) in enumerate(loader, start=1):
        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(img1, img2)
        loss = ce(logits, labels)

        loss_sum += float(loss.item()) * int(img1.size(0))
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        correct += int((preds == labels).sum().item())
        total += int(img1.size(0))

        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_scores.append(probs[:, 1].detach().cpu().numpy())

        if return_features:
            pair_feats = model.forward_pair_features(img1, img2)
            all_pair_feats.append(pair_feats.detach().cpu().numpy())

        if max_batches and batch_idx >= max_batches:
            break

    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    y_score = np.concatenate(all_scores) if all_scores else np.array([], dtype=np.float32)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro")) if len(y_true) else 0.0

    try:
        auc_score = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    except Exception:
        auc_score = 0.0

    metrics: Dict[str, Any] = {
        "loss": loss_sum / max(1, total),
        "acc1": correct / max(1, total),
        "macro_f1": macro_f1,
        "auc": auc_score,
    }

    if return_features:
        metrics["y_true"] = y_true
        metrics["y_score"] = y_score
        metrics["pair_features"] = np.concatenate(all_pair_feats) if all_pair_feats else np.zeros((0, 1))

    return metrics


def _plot_training_curves(history: list[Dict[str, float]], out_path: Path) -> None:
    if not history:
        return

    epochs = [int(h["epoch"]) for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["test_loss"] for h in history], label="Test")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["train_acc1"] for h in history], label="Train")
    axes[1].plot(epochs, [h["test_acc1"] for h in history], label="Test")
    axes[1].set_title("Top-1 Accuracy")
    axes[1].legend()

    axes[2].plot(epochs, [h["test_macro_f1"] for h in history], label="Test Macro-F1", color="green")
    axes[2].plot(epochs, [h["test_auc"] for h in history], label="Test AUC", color="purple")
    axes[2].set_title("F1 / AUC")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, out_path: Path) -> None:
    try:
        if len(np.unique(y_true)) < 2:
            print("Warning: ROC needs both classes; skip ROC plot.")
            return
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:0.4f})", linewidth=2)
        plt.plot([0, 1], [0, 1], "k--", lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Face Verification ROC (LoRA)")
        plt.legend(loc="lower right")
        plt.savefig(out_path)
        plt.close()
    except Exception as e:
        print(f"Warning: Failed to plot ROC curve: {e}")


def _plot_tsne(pair_features: np.ndarray, labels: np.ndarray, out_path: Path, max_samples: int = 2000) -> None:
    print("Computing t-SNE (this may take a while)...")
    try:
        if len(pair_features) == 0:
            print("Warning: empty features; skip t-SNE")
            return

        if len(pair_features) > max_samples:
            indices = np.random.choice(len(pair_features), max_samples, replace=False)
            feats = pair_features[indices]
            labs = labels[indices]
        else:
            feats = pair_features
            labs = labels

        if len(feats) < 3:
            print("Warning: too few samples for t-SNE; skip")
            return

        perplexity = min(30, max(2, (len(feats) - 1) // 3))
        tsne = TSNE(
            n_components=2,
            init="pca",
            learning_rate="auto",
            random_state=42,
            perplexity=perplexity,
        )
        embedded = tsne.fit_transform(feats)

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(embedded[:, 0], embedded[:, 1], c=labs, cmap="Spectral", s=10, alpha=0.7)
        plt.colorbar(scatter, label="Label (0=non-match, 1=match)")
        plt.title(f"t-SNE (Sampled {len(feats)} pairs)")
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
        if not p.is_dir():
            continue
        name = p.name
        if not name.startswith("train_lora"):
            continue
        suffix = name[len("train_lora") :]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return base_dir / f"train_lora{max_idx + 1}"


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default="")
    pre.add_argument("--write_default_config", type=str, default="")
    pre_args, _ = pre.parse_known_args()

    if (not pre_args.config) and (not pre_args.write_default_config) and len(sys.argv) == 1:
        cfg_dir = SCRIPT_DIR / "configs"
        candidates = sorted(cfg_dir.glob("lfw_lora*.json")) if cfg_dir.exists() else []
        if candidates:
            pre_args.config = str(candidates[0])

    defaults: Dict[str, Any] = {}
    if pre_args.config:
        defaults = _load_json(pre_args.config)

    if pre_args.write_default_config:
        print("Write config skipped.")
        return

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--data_root", type=str, default=defaults.get("data_root", ""))
    ap.add_argument("--dinov3_pth", type=str, default=defaults.get("dinov3_pth", ""))
    ap.add_argument("--output_dir", type=str, default=defaults.get("output_dir", ""))

    ap.add_argument("--pairs_train", type=str, default=str(defaults.get("pairs_train", "pairsDevTrain.txt")))
    ap.add_argument("--pairs_test", type=str, default=str(defaults.get("pairs_test", "pairsDevTest.txt")))
    ap.add_argument("--auto_extract", action="store_true", default=bool(defaults.get("auto_extract", True)))

    ap.add_argument("--img_size", type=int, default=int(defaults.get("img_size", 224)))
    ap.add_argument("--batch_size", type=int, default=int(defaults.get("batch_size", 32)))
    ap.add_argument("--num_workers", type=int, default=int(defaults.get("num_workers", 2)))

    ap.add_argument("--epochs", type=int, default=int(defaults.get("epochs", 5)))
    ap.add_argument("--lr", type=float, default=float(defaults.get("lr", 3e-4)))
    ap.add_argument("--weight_decay", type=float, default=float(defaults.get("weight_decay", 0.05)))
    ap.add_argument("--seed", type=int, default=int(defaults.get("seed", 42)))

    ap.add_argument("--head_dropout", type=float, default=float(defaults.get("head_dropout", 0.1)))

    ap.add_argument("--lora_r", type=int, default=int(defaults.get("lora_r", 8)))
    ap.add_argument("--lora_alpha", type=int, default=int(defaults.get("lora_alpha", 16)))
    ap.add_argument("--lora_dropout", type=float, default=float(defaults.get("lora_dropout", 0.05)))

    ap.add_argument("--amp", action="store_true", default=bool(defaults.get("amp", False)))
    ap.add_argument("--device", type=str, default=str(defaults.get("device", "cuda")))
    ap.add_argument(
        "--cuda_device",
        type=int,
        default=int(defaults.get("cuda_device", 0)),
        help="When device=cuda, choose which GPU index to use (e.g. 0 or 1).",
    )

    ap.add_argument("--save_best", action="store_true", default=bool(defaults.get("save_best", True)))
    ap.add_argument("--max_train_steps", type=int, default=int(defaults.get("max_train_steps", 0)))
    ap.add_argument("--max_test_batches", type=int, default=int(defaults.get("max_test_batches", 0)))
    ap.add_argument("--plot", action="store_true", default=bool(defaults.get("plot", True)))
    ap.add_argument("--save_split", action="store_true", default=bool(defaults.get("save_split", True)))

    ap.add_argument(
        "--data_usage",
        type=float,
        default=float(defaults.get("data_usage", 1.0)),
        help="使用 pairs 的比例 (0.0 ~ 1.0)，会按正负样本分别下采样以尽量保持平衡",
    )

    args = ap.parse_args()

    if not args.data_root or not args.dinov3_pth or not args.output_dir:
        raise SystemExit("Missing required args: --data_root, --dinov3_pth, --output_dir")

    base_out_dir = Path(args.output_dir)
    out_dir = _next_run_dir(base_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    print("Loading LFW pairs...")
    train_samples: List[LfwPairSample] = load_lfw_pairs(
        args.data_root,
        args.pairs_train,
        auto_extract=bool(args.auto_extract),
    )
    test_samples: List[LfwPairSample] = load_lfw_pairs(
        args.data_root,
        args.pairs_test,
        auto_extract=bool(args.auto_extract),
    )

    if args.data_usage < 1.0:
        print(f"Applying balanced subsample: using {args.data_usage * 100:.1f}% of pairs...")
        orig_tr, orig_te = len(train_samples), len(test_samples)
        train_samples = balanced_subsample(train_samples, args.data_usage, seed=args.seed)
        test_samples = balanced_subsample(test_samples, args.data_usage, seed=args.seed + 1)
        print(f"Train pairs: {orig_tr} -> {len(train_samples)}")
        print(f"Test pairs:  {orig_te} -> {len(test_samples)}")

    if args.save_split:
        save_pairs_split_json(
            out_dir / "split.json",
            train=train_samples,
            test=test_samples,
            meta={
                "data_root": str(args.data_root),
                "pairs_train": str(args.pairs_train),
                "pairs_test": str(args.pairs_test),
            },
        )

    (out_dir / "run_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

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
        LfwPairsDataset(train_samples, transform=build_transforms(args.img_size, train=True)),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        LfwPairsDataset(test_samples, transform=build_transforms(args.img_size, train=False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if not Path(args.dinov3_pth).exists():
        print(f"Warning: DINOv3 path {args.dinov3_pth} does not exist. Please check.")

    print("Building LoRA Model (Backbone + LoRA + Pair Head)...")
    dinov3_cfg = Dinov3ViTConfig(img_size=args.img_size)
    backbone = Dinov3ViTH16Plus(dinov3_cfg)
    if args.dinov3_pth:
        backbone.load_pretrained(args.dinov3_pth, strict=True)

    backbone = apply_lora(backbone, r=int(args.lora_r), alpha=int(args.lora_alpha), dropout=float(args.lora_dropout))
    model = Dinov3LoRASiameseMatcher(backbone, embed_dim=dinov3_cfg.embed_dim, head_dropout=float(args.head_dropout))
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable_params)} tensors (LoRA + Head)")

    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    ce = nn.CrossEntropyLoss()

    best_auc = -1.0
    history: list[Dict[str, float]] = []

    print("Start Training LoRA...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        total = 0
        correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for step, (img1, img2, lbl) in enumerate(pbar, 1):
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                logits = model(img1, img2)
                loss = ce(logits, lbl)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = int(img1.size(0))
            loss_sum += float(loss.item()) * bs
            correct += int((logits.argmax(1) == lbl).sum().item())
            total += bs
            pbar.set_postfix({"loss": f"{loss_sum / max(1,total):.4f}", "acc": f"{correct / max(1,total):.4f}"})

            if args.max_train_steps and step >= args.max_train_steps:
                break

        metrics = evaluate(model, test_loader, device, max_batches=args.max_test_batches)

        train_loss = loss_sum / max(1, total)
        train_acc = correct / max(1, total)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_acc1": float(train_acc),
                "test_loss": float(metrics["loss"]),
                "test_acc1": float(metrics["acc1"]),
                "test_macro_f1": float(metrics["macro_f1"]),
                "test_auc": float(metrics["auc"]),
            }
        )

        if args.plot:
            _plot_training_curves(history, out_dir / "curves.png")
            (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        ckpt = {
            "epoch": epoch,
            "dinov3_cfg": asdict(dinov3_cfg),
            "lora": {"r": int(args.lora_r), "alpha": int(args.lora_alpha), "dropout": float(args.lora_dropout)},
            "state_dict": model.state_dict(),
            "metrics": metrics,
            "class_names": ["non-match", "match"],
        }
        torch.save(ckpt, out_dir / "last.pth")

        if args.save_best and float(metrics["auc"]) > best_auc:
            best_auc = float(metrics["auc"])
            torch.save(ckpt, out_dir / "best.pth")

        print(
            f"Epoch {epoch}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
            f"Test Loss={metrics['loss']:.4f} Acc={metrics['acc1']:.4f} F1={metrics['macro_f1']:.4f} AUC={metrics['auc']:.4f}"
        )

    print("Running final evaluation for visualization (ROC & t-SNE)...")
    final_metrics = evaluate(
        model,
        test_loader,
        device,
        max_batches=args.max_test_batches,
        return_features=True,
    )

    if args.plot:
        _plot_roc_curve(final_metrics["y_true"], final_metrics["y_score"], out_dir / "roc_curve.png")
        _plot_tsne(final_metrics["pair_features"], final_metrics["y_true"], out_dir / "tsne_visualization.png")

    print(f"LoRA training done! Results saved to {out_dir}")


if __name__ == "__main__":
    main()
