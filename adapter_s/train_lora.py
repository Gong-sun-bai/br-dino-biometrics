from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# plotting / metrics (optional)
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    from sklearn.metrics import f1_score, roc_curve, auc
    from sklearn.preprocessing import label_binarize
    from sklearn.manifold import TSNE
except Exception:  # pragma: no cover
    f1_score = None
    roc_curve = None
    auc = None
    label_binarize = None
    TSNE = None

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

# Allow running as a script: `python lora/train_lora_socofing.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(WORKSPACE_ROOT))

from adapter_s.socofing_dataset import (
    group_split_by_subject,
    save_split_json,
    scan_socofing,
    split_within_subject,
    SocofingDataset,
    SocofingSample,
)
from lora.dinov3_vith16plus import Dinov3ViTConfig, Dinov3ViTH16Plus


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int, *, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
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


def stratified_sample(samples: List[SocofingSample], ratio: float) -> List[SocofingSample]:
    """Stratified sampling by label, keeping at least 1 sample per class."""
    if ratio >= 1.0:
        return list(samples)

    grouped: Dict[int, List[SocofingSample]] = defaultdict(list)
    for s in samples:
        grouped[int(s.label)].append(s)

    new_samples: List[SocofingSample] = []
    for label, cls_list in grouped.items():
        cls_list = list(cls_list)
        random.shuffle(cls_list)
        num = max(1, int(len(cls_list) * ratio))
        new_samples.extend(cls_list[:num])

    return new_samples


class Dinov3LoRAClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


def apply_lora(backbone: Dinov3ViTH16Plus, *, r: int, alpha: int, dropout: float) -> nn.Module:
    try:
        from peft import LoraConfig, get_peft_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "peft is required for LoRA training. Install it in your env, e.g. `pip install peft`."
        ) from e

    # Freeze base params first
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


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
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
    all_probs: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []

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

        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

        if return_features:
            all_probs.append(probs.detach().cpu().numpy())
            all_logits.append(logits.detach().cpu().numpy())

        if max_batches and batch_idx >= max_batches:
            break

    y_pred = np.concatenate(all_preds) if all_preds else np.zeros((0,), dtype=np.int64)
    y_true = np.concatenate(all_labels) if all_labels else np.zeros((0,), dtype=np.int64)

    macro_f1 = None
    if f1_score is not None and y_true.size > 0:
        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    metrics: Dict[str, Any] = {
        "loss": loss_sum / max(1, total),
        "acc1": correct / max(1, total),
    }
    if macro_f1 is not None:
        metrics["macro_f1"] = macro_f1

    if return_features:
        metrics["y_true"] = y_true
        metrics["y_probs"] = np.concatenate(all_probs) if all_probs else np.zeros((0, num_classes), dtype=np.float32)
        metrics["features"] = np.concatenate(all_logits) if all_logits else np.zeros((0, num_classes), dtype=np.float32)
        metrics["num_classes"] = int(num_classes)

    return metrics


def _plot_training_curves(history: list[Dict[str, float]], out_path: Path) -> None:
    if plt is None or not history:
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

    if "test_macro_f1" in history[0]:
        axes[2].plot(epochs, [h.get("test_macro_f1", 0.0) for h in history], label="Test Macro-F1", color="green")
        axes[2].set_title("Macro-F1")
        axes[2].legend()
    else:
        axes[2].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_roc_curve(y_true: np.ndarray, y_probs: np.ndarray, num_classes: int, out_path: Path) -> None:
    if plt is None or roc_curve is None or auc is None or label_binarize is None:
        return
    try:
        y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
        fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
        roc_auc_micro = auc(fpr_micro, tpr_micro)

        plt.figure(figsize=(8, 6))
        plt.plot(
            fpr_micro,
            tpr_micro,
            label=f"Micro-average ROC (AUC = {roc_auc_micro:0.4f})",
            color="deeppink",
            linestyle=":",
            linewidth=4,
        )
        plt.plot([0, 1], [0, 1], "k--", lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Multi-class ROC")
        plt.legend(loc="lower right")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path)
        plt.close()
    except Exception as e:
        print(f"Warning: Failed to plot ROC curve: {e}")


def _plot_tsne(features: np.ndarray, labels: np.ndarray, out_path: Path, *, max_samples: int = 2000) -> None:
    if plt is None or TSNE is None:
        return

    print("Computing t-SNE (this may take a while)...")
    try:
        if len(features) > max_samples:
            indices = np.random.choice(len(features), max_samples, replace=False)
            features = features[indices]
            labels = labels[indices]

        n_samples = int(len(features))
        if n_samples < 3:
            print("Warning: Too few samples for t-SNE; skipping.")
            return

        # sklearn TSNE requires perplexity < n_samples
        max_perp = max(2, (n_samples - 1) // 3)
        perplexity = min(30, max_perp)

        tsne = TSNE(
            n_components=2,
            init="pca",
            learning_rate="auto",
            perplexity=perplexity,
            random_state=42,
        )
        X_embedded = tsne.fit_transform(features)

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(
            X_embedded[:, 0],
            X_embedded[:, 1],
            c=labels,
            cmap="Spectral",
            s=10,
            alpha=0.7,
        )
        plt.colorbar(scatter, label="Class ID")
        plt.title(f"t-SNE Visualization (Sampled {len(features)} points)")
        out_path.parent.mkdir(parents=True, exist_ok=True)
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
        suffix = name[5:]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return base_dir / f"train_lora{max_idx + 1}"


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default="", help="Path to JSON config")
    pre_args, _ = pre.parse_known_args()

    # Convenience: allow running with no args.
    if (not pre_args.config) and len(sys.argv) == 1:
        default_cfg = SCRIPT_DIR / "config_lora_socofing.json"
        if default_cfg.exists():
            pre_args.config = str(default_cfg)
            print(f"auto config: {pre_args.config}")

    defaults: Dict[str, Any] = _load_json(pre_args.config) if pre_args.config else {}

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--data_root", type=str, default=defaults.get("data_root", ""))
    ap.add_argument("--dinov3_pth", type=str, default=defaults.get("dinov3_pth", ""))
    ap.add_argument("--output_dir", type=str, default=defaults.get("output_dir", ""))

    ap.add_argument("--task", type=str, default=defaults.get("task", "binary"), choices=["binary", "difficulty4", "identity"])
    ap.add_argument(
        "--identity_source",
        type=str,
        default=str(defaults.get("identity_source", "real")),
        choices=["real", "all"],
        help="For task=identity: use only Real images or all (Real+Altered)",
    )

    ap.add_argument("--img_size", type=int, default=int(defaults.get("img_size", 224)))
    ap.add_argument("--batch_size", type=int, default=int(defaults.get("batch_size", 32)))
    ap.add_argument("--num_workers", type=int, default=int(defaults.get("num_workers", 0)))

    ap.add_argument("--epochs", type=int, default=int(defaults.get("epochs", 10)))
    ap.add_argument("--lr", type=float, default=float(defaults.get("lr", 3e-4)))
    ap.add_argument("--weight_decay", type=float, default=float(defaults.get("weight_decay", 0.05)))

    ap.add_argument("--seed", type=int, default=int(defaults.get("seed", 42)))
    ap.add_argument("--test_ratio", type=float, default=float(defaults.get("test_ratio", 0.2)))

    ap.add_argument("--amp", action="store_true", default=bool(defaults.get("amp", False)))
    ap.add_argument("--device", type=str, default=str(defaults.get("device", "cuda")))
    ap.add_argument(
        "--cuda_device",
        type=int,
        default=int(defaults.get("cuda_device", 0)),
        help="When device=cuda, choose which GPU index to use (e.g. 0 or 1).",
    )

    ap.add_argument("--save_best", action="store_true", default=bool(defaults.get("save_best", True)))
    ap.add_argument("--plot", action="store_true", default=bool(defaults.get("plot", True)))
    ap.add_argument("--save_split", action="store_true", default=bool(defaults.get("save_split", True)))

    ap.add_argument("--max_train_steps", type=int, default=int(defaults.get("max_train_steps", 0)))
    ap.add_argument("--max_test_batches", type=int, default=int(defaults.get("max_test_batches", 0)))

    ap.add_argument(
        "--data_usage",
        type=float,
        default=float(defaults.get("data_usage", 1.0)),
        help="use a fraction of the dataset (0..1); sampled per-class",
    )

    # LoRA params
    ap.add_argument("--lora_r", type=int, default=int(defaults.get("lora_r", 16)))
    ap.add_argument("--lora_alpha", type=int, default=int(defaults.get("lora_alpha", 32)))
    ap.add_argument("--lora_dropout", type=float, default=float(defaults.get("lora_dropout", 0.05)))

    args = ap.parse_args()

    if not args.data_root or not args.dinov3_pth or not args.output_dir:
        raise SystemExit("Missing required args: --data_root, --dinov3_pth, --output_dir (or set them in --config)")

    set_seed(args.seed)

    base_out_dir = Path(args.output_dir)
    out_dir = _next_run_dir(base_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
            SocofingSample(
                path=s.path,
                label=subject_to_label[s.subject_id],
                subject_id=s.subject_id,
                difficulty=s.difficulty,
                alteration_type=s.alteration_type,
            )
            for s in raw_samples
        ]
        class_names = [str(sid) for sid in subjects]
        print(f"Identity task: {len(subjects)} classes found.")
        train_samples, test_samples = split_within_subject(samples, test_ratio=args.test_ratio, seed=args.seed)

    if args.data_usage < 1.0:
        print(f"Applying stratified sampling: using {args.data_usage * 100:.1f}% of data...")
        train_samples = stratified_sample(train_samples, args.data_usage)
        test_samples = stratified_sample(test_samples, args.data_usage)

    if bool(args.save_split):
        save_split_json(
            out_dir / "split.json",
            train=train_samples,
            test=test_samples,
            class_names=class_names,
            meta={
                "data_root": str(Path(args.data_root).resolve()),
                "task": args.task,
                "seed": args.seed,
                "test_ratio": args.test_ratio,
            },
        )

    (out_dir / "run_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    device_str = str(args.device)
    if device_str == "cpu":
        device = torch.device("cpu")
    elif not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU. Consider smaller img_size/batch_size for speed.")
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
        drop_last=False,
    )
    test_loader = DataLoader(
        SocofingDataset(test_samples, transform=build_transforms(args.img_size, train=False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    dinov3_cfg = Dinov3ViTConfig(img_size=args.img_size)
    backbone = Dinov3ViTH16Plus(dinov3_cfg)
    backbone.load_pretrained(args.dinov3_pth, strict=True)

    backbone = apply_lora(backbone, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    model = Dinov3LoRAClassifier(backbone=backbone, embed_dim=dinov3_cfg.embed_dim, num_classes=len(class_names))
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    ce = nn.CrossEntropyLoss()

    best_acc = -1.0
    history: list[Dict[str, float]] = []

    print("Start Training...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        total = 0
        correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for step, (img, lbl) in enumerate(pbar, 1):
            img = img.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            use_amp = bool(args.amp and device.type == "cuda")
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(img)
                loss = ce(logits, lbl)

            if use_amp and (not torch.isfinite(loss)):
                # Fallback to fp32 for this step if AMP overflows
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=False):
                    logits = model(img)
                    loss = ce(logits, lbl)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = int(img.size(0))
            loss_sum += float(loss.item()) * bs
            correct += int((logits.argmax(1) == lbl).sum().item())
            total += bs

            pbar.set_postfix({"loss": f"{loss_sum / max(1, total):.4f}", "acc": f"{correct / max(1, total):.4f}"})

            if int(args.max_train_steps) > 0 and step >= int(args.max_train_steps):
                break

        metrics = evaluate(
            model,
            test_loader,
            device,
            num_classes=len(class_names),
            max_batches=int(args.max_test_batches),
            return_features=False,
        )

        train_loss = loss_sum / max(1, total)
        train_acc = correct / max(1, total)

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc1": float(train_acc),
            "test_loss": float(metrics["loss"]),
            "test_acc1": float(metrics["acc1"]),
        }
        if "macro_f1" in metrics:
            row["test_macro_f1"] = float(metrics["macro_f1"])

        history.append(row)

        if bool(args.plot):
            _plot_training_curves(history, out_dir / "curves.png")

        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        ckpt = {
            "epoch": epoch,
            "dinov3_cfg": asdict(dinov3_cfg),
            "run_args": vars(args),
            "class_names": class_names,
            "state_dict": model.state_dict(),
            "metrics": metrics,
        }
        torch.save(ckpt, out_dir / "last.pth")

        if bool(args.save_best) and float(metrics["acc1"]) > best_acc:
            best_acc = float(metrics["acc1"])
            torch.save(ckpt, out_dir / "best.pth")

        f1_txt = f" F1={metrics.get('macro_f1', float('nan')):.4f}" if "macro_f1" in metrics else ""
        print(
            f"Epoch {epoch}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
            f"Test Loss={metrics['loss']:.4f} Acc={metrics['acc1']:.4f}{f1_txt}"
        )

    print("Running final evaluation for visualization (ROC & t-SNE)...")
    final_metrics = evaluate(
        model,
        test_loader,
        device,
        num_classes=len(class_names),
        max_batches=int(args.max_test_batches),
        return_features=True,
    )

    if bool(args.plot) and "y_true" in final_metrics:
        _plot_tsne(final_metrics["features"], final_metrics["y_true"], out_dir / "tsne_visualization.png")
        _plot_roc_curve(
            final_metrics["y_true"],
            final_metrics["y_probs"],
            num_classes=len(class_names),
            out_path=out_dir / "roc_curve.png",
        )

    print(f"All done! Results saved to {out_dir}")


if __name__ == "__main__":
    main()
