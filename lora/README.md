# DINOv3 LoRA 微调（CASIA-WebFace / RecordIO）

这是一套“**对你本地 DINOv3 权重（`.pth`）做 LoRA 微调**”的最小训练工程。

默认数据与权重路径（相对工作区根目录 `e:\生物课设`）：
- 数据：`data/archive/casia-webface/{property,train.rec,train.idx}`
- 权重：`dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth`

## 项目结构

`lora/`
- `config.json`：训练配置（建议只改它）
- `run_train.ps1`：一键启动脚本
- `train_lora_dinov3.py`：训练入口（LoRA 注入、训练/验证、保存、记录指标、出图）
- `dinov3_vith16plus.py`：DINOv3 ViT-H/16+骨干（严格匹配并加载你的 `.pth` 的 state_dict）
- `casia_recordio.py`：CASIA-WebFace RecordIO 数据集读取（`train.rec/train.idx`）
- `requirements.txt`：依赖记录（不要求改环境，仅用于说明/复现）

## 快速冒烟测试（建议先跑）

在工作区根目录（`e:\生物课设`）执行：

```powershell
Set-Location "e:\生物课设"
& D:\anconda\envs\lora\python.exe -u -m lora.train_lora_dinov3 --max-items 64 --epochs 1 --batch-size 2 --num-workers 0 --output-dir "lora/output_smoke"
```

## 只改配置、直接运行（最省事）

1) 修改 `lora/config.json`

2) 直接运行（无需再写一堆参数）：

```powershell
Set-Location "e:\生物课设"
& .\lora\run_train.ps1
```

或（仍然用你的 python 路径，但不带参数）：

```powershell
Set-Location "e:\生物课设"
& D:\anconda\envs\lora\python.exe -u -m lora.train_lora_dinov3
```

也可以直接跑脚本（同样会自动读取 `lora/config.json`）：

```powershell
Set-Location "e:\生物课设"
& D:\anconda\envs\lora\python.exe .\lora\train_lora_dinov3.py
```

## 正式训练

默认会读取：
- 数据：`data/archive/casia-webface/{property,train.rec,train.idx}`
- 权重：`dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth`

示例：

```powershell
Set-Location "e:\生物课设"
& D:\anconda\envs\lora\python.exe -u -m lora.train_lora_dinov3 --epochs 10 --batch-size 64 --num-workers 4 --lr 2e-4 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --output-dir "lora/output_run1"
```

如需自定义路径：

```powershell
& D:\anconda\envs\lora\python.exe -u -m lora.train_lora_dinov3 --data-dir "data/archive/casia-webface" --dinov3-pth "dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth" --output-dir "lora/output_run1"
```

## 输出

### 权重/适配器保存

默认**每个 epoch 保存一次**（你可以在配置里改）：
- `output_dir/adapter_epoch{E}/`：LoRA adapter（PEFT 格式，`save_pretrained`）
- `output_dir/head_epoch{E}.pt`：分类头参数 + 训练时的ViT配置

配置项：
- `save_every_epochs`：每隔多少个 epoch 保存一次（例如 `5` 表示 0/5/10/... 以及最后一轮会保存）
- `save_best`：如果有验证集（`val_ratio>0`），按 `val_loss` 额外保存一份 best：
	- `output_dir/adapter_best/`
	- `output_dir/head_best.pt`

### 训练过程记录与可视化

训练时会输出日志并写入：
- `output_dir/metrics.jsonl`：逐步训练指标（loss/lr/grad_norm）与逐轮验证指标（val_loss/val_acc1）

训练后会生成图片（在 `output_dir/plots/`）：
- `curves.png`：
	- 训练 loss（按 step）
	- 验证 loss / acc@1（按 epoch）
	- lr 与 grad_norm（按 step）
- `sample_batch.png`：第一轮第一批增强后的输入样例网格图
- `emb_norm_hist_epoch{E}.png`：验证 batch 的 CLS embedding 范数分布直方图

### Windows 训练小贴士

- 如果你发现“启动时卡住”：通常是 DataLoader 在启动 worker 或读第一批数据。
	- 建议先把 `num_workers` 设成 `0` 或 `2`。
	- 脚本会打印 `Warming up dataloader...`，方便判断卡点。

> 提示：分类头是针对 CASIA 的 `10572` 类（来自 `data/archive/casia-webface/property`）。

## 配置项说明（`lora/config.json`）

- `data_dir`：数据目录（包含 `property/train.rec/train.idx`）
- `dinov3_pth`：DINOv3 预训练权重 `.pth`
- `output_dir`：输出目录
- `batch_size`：batch size
- `num_workers`：DataLoader worker 数（Windows 建议先小一点）
- `epochs`：训练轮数
- `lr`：学习率（AdamW）
- `weight_decay`：权重衰减
- `grad_accum`：梯度累积步数
- `log_every`：每多少个“优化步”(global_step) 打印一次日志
- `grad_clip_norm`：梯度裁剪阈值（<=0 表示不裁剪）
- `lora_r/lora_alpha/lora_dropout`：LoRA 超参
- `val_ratio`：验证集比例（0 表示不做验证）
- `seed`：随机种子
- `no_amp`：true 表示关闭 AMP
- `save_every_epochs`：保存频率
- `save_best`：是否额外保存 best
- `max_items`：调试用（0=全量，>0=只取前N条样本）
