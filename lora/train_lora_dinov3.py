from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

# Allow running as a script: `python lora/train_lora_dinov3.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(WORKSPACE_ROOT))

from lora.casia_recordio import CasiaWebFaceRecordIO, parse_casia_property
from lora.dinov3_vith16plus import Dinov3ViTConfig, Dinov3ViTH16Plus


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _denorm(img: torch.Tensor) -> torch.Tensor:
    # img: (3,H,W)
    mean = torch.tensor(IMAGENET_MEAN, device=img.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=img.device)[:, None, None]
    x = img * std + mean
    return x.clamp(0, 1)


def _save_image_grid(images: torch.Tensor, path: Path, nrow: int = 8, title: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torchvision.utils import make_grid

    imgs = images.detach().cpu()
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(0)
    # Denorm for visualization
    imgs = torch.stack([_denorm(x) for x in imgs], dim=0)
    grid = make_grid(imgs, nrow=nrow)
    grid = grid.permute(1, 2, 0).numpy()

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 8))
    if title:
        plt.title(title)
    plt.imshow(grid)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(str(path), dpi=160)
    plt.close()


def _write_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _plot_curves(metrics: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)

    steps = metrics.get("step", [])
    train_loss = metrics.get("train_loss", [])
    lr = metrics.get("lr", [])
    grad_norm = metrics.get("grad_norm", [])

    epochs = metrics.get("epoch", [])
    val_loss = metrics.get("val_loss", [])
    val_acc = metrics.get("val_acc1", [])

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))

    ax = axs[0, 0]
    if steps and train_loss:
        ax.plot(steps, train_loss, linewidth=1)
    ax.set_title("Train Loss (step)")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")

    ax = axs[0, 1]
    if epochs and val_loss:
        ax.plot(epochs, val_loss, marker="o")
    ax.set_title("Val Loss (epoch)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")

    ax = axs[1, 0]
    if epochs and val_acc:
        ax.plot(epochs, val_acc, marker="o")
    ax.set_title("Val Acc@1 (epoch)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("acc")

    ax = axs[1, 1]
    if steps and lr:
        ax.plot(steps, lr, linewidth=1, label="lr")
    if steps and grad_norm:
        ax.plot(steps, grad_norm, linewidth=1, label="grad_norm")
    ax.set_title("LR / GradNorm (step)")
    ax.set_xlabel("step")
    ax.legend()

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=160)
    plt.close(fig)


@dataclass
class TrainConfig:
    data_dir: str
    dinov3_pth: str
    output_dir: str

    batch_size: int
    num_workers: int
    epochs: int
    lr: float
    weight_decay: float
    grad_accum: int

    log_every: int
    grad_clip_norm: float

    save_every_epochs: int
    save_best: bool

    lora_r: int
    lora_alpha: int
    lora_dropout: float

    val_ratio: float
    seed: int

    amp: bool


class Dinov3FaceClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = ce(logits, labels)
        loss_sum += float(loss.item()) * images.size(0)
        pred = logits.argmax(dim=1)
        correct += int((pred == labels).sum().item())
        total += int(images.size(0))

    return {
        "loss": loss_sum / max(1, total),
        "acc1": correct / max(1, total),
    }


def apply_lora(backbone: Dinov3ViTH16Plus, r: int, alpha: int, dropout: float) -> nn.Module:
    from peft import LoraConfig, get_peft_model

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

    peft_backbone = get_peft_model(backbone, lora_cfg)
    return peft_backbone


def split_indices(n: int, val_ratio: float, seed: int) -> Tuple[list, list]:
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    val_n = int(n * val_ratio)
    return idx[val_n:], idx[:val_n]


def _resolve_under_root(p: str) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    return str((WORKSPACE_ROOT / path).resolve())


def _auto_increment_run_dir(base_out_dir: Path, prefix: str = "train") -> Path:
    """Create a new run directory under base_out_dir: base_out_dir/trainX.

    - If base_out_dir already ends with `${prefix}\d+`, use it as-is.
    - Otherwise, create base_out_dir if needed and pick next X by scanning
      existing `${prefix}\d+` subdirectories.
    """

    base_out_dir = base_out_dir.resolve()

    # If user already points to a specific run dir (e.g., output_run1/train3), keep it.
    if re.fullmatch(rf"{re.escape(prefix)}(\d+)", base_out_dir.name):
        base_out_dir.mkdir(parents=True, exist_ok=True)
        return base_out_dir

    base_out_dir.mkdir(parents=True, exist_ok=True)

    existing: list[int] = []
    for p in base_out_dir.iterdir():
        if not p.is_dir():
            continue
        m = re.fullmatch(rf"{re.escape(prefix)}(\d+)", p.name)
        if m:
            try:
                existing.append(int(m.group(1)))
            except Exception:
                pass

    next_idx = (max(existing) + 1) if existing else 1
    run_dir = base_out_dir / f"{prefix}{next_idx}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main() -> None:
    """主训练入口。

    设计目标：
    - 用户只改 `lora/config.json` 即可直接 `python lora/train_lora_dinov3.py` 开跑
    - 兼容 Windows DataLoader 多进程（spawn）
    - 记录训练/验证指标并自动出图，训练结束能直观看到变化
    """
    default_cfg = {
        "data_dir": str(WORKSPACE_ROOT / "data/archive/casia-webface"),
        "dinov3_pth": str(WORKSPACE_ROOT / "dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"),
        "output_dir": str(SCRIPT_DIR / "output"),
        "batch_size": 64,
        "num_workers": 4,
        "epochs": 1,
        "lr": 2e-4,
        "weight_decay": 0.05,
        "grad_accum": 1,
        "log_every": 20,
        "grad_clip_norm": 1.0,
        "save_every_epochs": 1,
        "save_best": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "val_ratio": 0.01,
        "seed": 42,
        "no_amp": False,
        "max_items": 0,
    }

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(SCRIPT_DIR / "config.json"))
    pre.add_argument("--ignore-config", action="store_true")
    pre_args, remaining = pre.parse_known_args()

    file_cfg = {}
    cfg_path = Path(pre_args.config)
    if (not pre_args.ignore_config) and cfg_path.exists():
        try:
            file_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(file_cfg, dict):
                raise ValueError("config root must be an object")
        except Exception as e:
            raise RuntimeError(f"Failed to load config JSON: {cfg_path}: {e}")

    merged_defaults = {**default_cfg, **file_cfg}

    # Normalize common path fields (supports relative paths inside config.json)
    for k in ("data_dir", "dinov3_pth", "output_dir"):
        if k in merged_defaults and isinstance(merged_defaults[k], str):
            merged_defaults[k] = _resolve_under_root(merged_defaults[k])

    ap = argparse.ArgumentParser(description="LoRA finetune DINOv3 ViT-H/16+ on CASIA-WebFace RecordIO")
    ap.add_argument("--config", type=str, default=str(cfg_path))
    ap.add_argument("--ignore-config", action="store_true")

    ap.add_argument("--data-dir", type=str, default=merged_defaults["data_dir"])
    ap.add_argument("--dinov3-pth", type=str, default=merged_defaults["dinov3_pth"])
    ap.add_argument("--output-dir", type=str, default=merged_defaults["output_dir"])

    ap.add_argument("--batch-size", type=int, default=int(merged_defaults["batch_size"]))
    ap.add_argument("--num-workers", type=int, default=int(merged_defaults["num_workers"]))
    ap.add_argument("--epochs", type=int, default=int(merged_defaults["epochs"]))
    ap.add_argument("--lr", type=float, default=float(merged_defaults["lr"]))
    ap.add_argument("--weight-decay", type=float, default=float(merged_defaults["weight_decay"]))
    ap.add_argument("--grad-accum", type=int, default=int(merged_defaults["grad_accum"]))
    ap.add_argument("--log-every", type=int, default=int(merged_defaults.get("log_every", 20)))
    ap.add_argument("--grad-clip-norm", type=float, default=float(merged_defaults.get("grad_clip_norm", 1.0)))
    ap.add_argument("--save-every-epochs", type=int, default=int(merged_defaults.get("save_every_epochs", 1)))
    ap.add_argument("--save-best", action="store_true", default=bool(merged_defaults.get("save_best", True)))

    ap.add_argument("--lora-r", type=int, default=int(merged_defaults["lora_r"]))
    ap.add_argument("--lora-alpha", type=int, default=int(merged_defaults["lora_alpha"]))
    ap.add_argument("--lora-dropout", type=float, default=float(merged_defaults["lora_dropout"]))

    ap.add_argument("--val-ratio", type=float, default=float(merged_defaults["val_ratio"]))
    ap.add_argument("--seed", type=int, default=int(merged_defaults["seed"]))
    ap.add_argument("--no-amp", action="store_true", default=bool(merged_defaults.get("no_amp", False)))

    ap.add_argument(
        "--max-items",
        type=int,
        default=int(merged_defaults.get("max_items", 0)),
        help="debug: limit dataset size (0 = no limit)",
    )
    args = ap.parse_args(remaining)

    cfg = TrainConfig(
        data_dir=_resolve_under_root(args.data_dir),
        dinov3_pth=_resolve_under_root(args.dinov3_pth),
        output_dir=_resolve_under_root(args.output_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_accum=max(1, args.grad_accum),
        log_every=max(1, int(args.log_every)),
        grad_clip_norm=float(args.grad_clip_norm),
        save_every_epochs=max(1, int(args.save_every_epochs)),
        save_best=bool(args.save_best),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        val_ratio=args.val_ratio,
        seed=args.seed,
        amp=not args.no_amp,
    )

    set_seed(cfg.seed)

    data_dir = Path(cfg.data_dir)
    prop = parse_casia_property(str(data_dir / "property"))
    rec_path = str(data_dir / "train.rec")
    idx_path = str(data_dir / "train.idx")

    # 数据增强：这里用的是比较轻量的分类常见增强（随机裁剪、翻转、ImageNet归一化）
    tfs = build_transforms(prop.height)
    ds = CasiaWebFaceRecordIO(
        rec_path=rec_path,
        idx_path=idx_path,
        transform=tfs,
        max_items=(args.max_items if args.max_items > 0 else None),
        show_progress=True,
    )

    print(f"Dataset ready: {len(ds)} samples")

    # 切分训练/验证集（简单随机切分；可用 seed 保证可复现）
    train_idx, val_idx = split_indices(len(ds), cfg.val_ratio, cfg.seed)
    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx) if len(val_idx) > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
        if val_ds is not None
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Windows 下 DataLoader 多进程启动/首批解码会比较慢，提前打点方便判断“卡在哪”。
    print(f"DataLoader: num_workers={cfg.num_workers}, batch_size={cfg.batch_size}")
    print("Warming up dataloader (fetching 1 batch)...")
    _it = iter(train_loader)
    _ = next(_it)
    del _it
    print("Dataloader warmup done.")

    vit_cfg = Dinov3ViTConfig(img_size=prop.height)
    # DINOv3 ViT-H/16+ 骨干，严格加载你提供的本地权重
    backbone = Dinov3ViTH16Plus(vit_cfg)
    backbone.load_pretrained(cfg.dinov3_pth, strict=True)

    # LoRA 注入：冻结骨干，仅训练 LoRA 适配器 + 分类头
    backbone = apply_lora(backbone, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)

    model = Dinov3FaceClassifier(backbone=backbone, embed_dim=vit_cfg.embed_dim, num_classes=prop.num_classes)
    model.to(device)

    # Ensure head is trainable
    for p in model.head.parameters():
        p.requires_grad = True

    # 只优化可训练参数（LoRA + head）
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))
    ce = nn.CrossEntropyLoss()

    # Output directory: create a new run folder each launch (output_dir/trainX)
    base_out_dir = Path(cfg.output_dir)
    out_dir = _auto_increment_run_dir(base_out_dir, prefix="train")
    cfg.output_dir = str(out_dir)
    print(f"Run output dir: {out_dir}")

    metrics_path = out_dir / "metrics.jsonl"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Keep an in-memory copy for plotting
    metrics_mem = {
        "step": [],
        "train_loss": [],
        "lr": [],
        "grad_norm": [],
        "epoch": [],
        "val_loss": [],
        "val_acc1": [],
    }

    global_step = 0
    best_val_loss = float("inf")
    best_epoch = -1
    model.train()
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)

        # tqdm 显示每个 epoch 的 batch 进度
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"epoch {epoch}", leave=True)
        for step, (images, labels) in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Save a quick visual of augmented inputs (first batch of first epoch)
            if epoch == 0 and step == 0:
                try:
                    _save_image_grid(images[: min(16, images.size(0))], plots_dir / "sample_batch.png", nrow=4, title="Augmented inputs")
                except Exception:
                    pass

            with torch.cuda.amp.autocast(enabled=(scaler.is_enabled())):
                logits = model(images)
                loss = ce(logits, labels) / cfg.grad_accum

            scaler.scale(loss).backward()

            pbar.set_postfix(loss=float(loss.item() * cfg.grad_accum))

            if (step + 1) % cfg.grad_accum == 0:
                # grad clip (unscale first when using AMP)
                grad_norm_val = float("nan")
                if cfg.grad_clip_norm and cfg.grad_clip_norm > 0:
                    if scaler.is_enabled():
                        scaler.unscale_(opt)
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=cfg.grad_clip_norm)
                    grad_norm_val = float(grad_norm.item()) if hasattr(grad_norm, "item") else float(grad_norm)

                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                lr_val = float(opt.param_groups[0]["lr"])
                loss_val = float(loss.item() * cfg.grad_accum)
                metrics_mem["step"].append(global_step)
                metrics_mem["train_loss"].append(loss_val)
                metrics_mem["lr"].append(lr_val)
                metrics_mem["grad_norm"].append(grad_norm_val)
                _write_jsonl(
                    metrics_path,
                    {
                        "type": "train_step",
                        "epoch": epoch,
                        "step": global_step,
                        "loss": loss_val,
                        "lr": lr_val,
                        "grad_norm": grad_norm_val,
                    },
                )

                if global_step % cfg.log_every == 0:
                    print(f"epoch {epoch} step {global_step} loss {loss_val:.4f} lr {lr_val:.2e} grad_norm {grad_norm_val:.3f}")

        # 评估：在验证集上算 loss / acc
        if val_loader is not None:
            metrics = evaluate(model, val_loader, device)
            print(f"epoch {epoch} val_loss {metrics['loss']:.4f} val_acc1 {metrics['acc1']:.4f}")

            metrics_mem["epoch"].append(epoch)
            metrics_mem["val_loss"].append(float(metrics["loss"]))
            metrics_mem["val_acc1"].append(float(metrics["acc1"]))
            _write_jsonl(
                metrics_path,
                {
                    "type": "val_epoch",
                    "epoch": epoch,
                    "val_loss": float(metrics["loss"]),
                    "val_acc1": float(metrics["acc1"]),
                },
            )

            # 记录 best（按 val_loss）
            if cfg.save_best and float(metrics["loss"]) < best_val_loss:
                best_val_loss = float(metrics["loss"])
                best_epoch = epoch

            # Embedding norm distribution on a small val batch
            try:
                model.eval()
                images, _labels = next(iter(val_loader))
                images = images.to(device, non_blocking=True)
                feats = model.backbone(images)
                norms = feats.float().norm(dim=1).detach().cpu().numpy()

                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                plt.figure(figsize=(6, 4))
                plt.hist(norms, bins=30)
                plt.title(f"CLS embedding norm (epoch {epoch})")
                plt.xlabel("norm")
                plt.ylabel("count")
                plt.tight_layout()
                plt.savefig(str(plots_dir / f"emb_norm_hist_epoch{epoch}.png"), dpi=160)
                plt.close()
            except Exception:
                pass

            # Curves snapshot per epoch
            try:
                _plot_curves(metrics_mem, plots_dir / "curves.png")
            except Exception:
                pass
        else:
            # Still save train-only curves
            try:
                _plot_curves(metrics_mem, plots_dir / "curves.png")
            except Exception:
                pass

        # 保存：默认每个 epoch 保存一次；可通过 cfg.save_every_epochs 调整
        should_save = ((epoch % cfg.save_every_epochs) == 0) or (epoch == cfg.epochs - 1)
        if should_save:
            adapter_dir = out_dir / f"adapter_epoch{epoch}"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.backbone.save_pretrained(str(adapter_dir))
            torch.save(
                {"head": model.head.state_dict(), "cfg": vit_cfg.__dict__, "num_classes": prop.num_classes},
                out_dir / f"head_epoch{epoch}.pt",
            )

        # 额外保存 best（如果有验证集且开启 save_best）
        if cfg.save_best and best_epoch == epoch:
            best_dir = out_dir / "adapter_best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.backbone.save_pretrained(str(best_dir))
            torch.save(
                {
                    "head": model.head.state_dict(),
                    "cfg": vit_cfg.__dict__,
                    "num_classes": prop.num_classes,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                },
                out_dir / "head_best.pt",
            )

    if cfg.save_best and best_epoch >= 0:
        print(f"Best: epoch={best_epoch} val_loss={best_val_loss:.4f} (saved to adapter_best/head_best.pt)")
    print(f"Done. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    # Windows DataLoader needs this guard.
    main()
