# DINOv3 LoRA 微调（SOCOFing）

本说明对应：
- 训练脚本：`lora/train_lora_socofing.py`
- 配置文件：`lora/config_lora_socofing.json`

## 一键运行（按配置文件）

在工作区根目录 `e:\生物课设`：

```powershell
Set-Location "e:\生物课设"
& D:\anconda\envs\lora\python.exe e:/生物课设/lora/train_lora_socofing.py
```

指定其它配置文件：

```powershell
Set-Location "e:\生物课设"
& D:\anconda\envs\lora\python.exe e:/生物课设/lora/train_lora_socofing.py --config e:/生物课设/lora/config_lora_socofing.json
```

## 多 GPU（两张 3090）选卡

在 `config_lora_socofing.json` 中：
- `device: "cuda"`
- `cuda_device: 0` 使用第 1 张卡
- `cuda_device: 1` 使用第 2 张卡

也可以命令行覆盖：

```powershell
& D:\anconda\envs\lora\python.exe e:/生物课设/lora/train_lora_socofing.py --cuda_device 1
```

## 输出目录结构

`output_dir/trainX/`（每次运行自动递增 `train1/train2/...`）
- `run_args.json`：本次运行的全部参数快照
- `split.json`：本次 train/test 划分（可通过 `save_split` 关闭）
- `history.json`：每个 epoch 的 loss/acc（以及可选 macro-F1）
- `curves.png`：loss/acc 曲线（可通过 `plot` 关闭）
- `last.pth`：最后一轮 checkpoint
- `best.pth`：按测试集 `acc1` 最优的 checkpoint（可通过 `save_best` 关闭）
- `roc_curve.png`：ROC（需要 `scikit-learn`，且 `plot=true`）
- `tsne_visualization.png`：t-SNE（需要 `scikit-learn`，且 `plot=true`；样本过少会自动跳过）

## 任务（task）说明

`task` 支持：
- `"binary"`：二分类篡改检测（Real vs Altered）
- `"difficulty4"`：四分类（real/easy/medium/hard）
- `"identity"`：身份识别（600 类 subject_id）

`identity_source` 只在 `task="identity"` 时生效：
- `"real"`：只用 Real 做身份识别
- `"all"`：Real + Altered 都参与身份识别

## 配置文件字段说明（config_lora_socofing.json）

### 路径
- `data_root`：SOCOFing 根目录（应包含 `Real/` 与 `Altered/`）
- `dinov3_pth`：DINOv3 预训练权重 `.pth`
- `output_dir`：输出根目录（脚本会在里面建 `trainX/`）

### 数据与任务
- `task`：`binary` / `difficulty4` / `identity`
- `identity_source`：`real` / `all`（仅 identity）
- `img_size`：输入尺寸（常用 `112` 或 `224`；越大越吃显存/越慢）
- `batch_size`：批大小（OOM 就调小）
- `num_workers`：DataLoader workers（Windows 建议先 `0`）
- `test_ratio`：测试集比例（例如 `0.2`）
- `data_usage`：使用数据比例（0~1），按类别做分层采样（smoke 可设小一点）

### 训练超参
- `epochs`：训练轮数
- `lr`：学习率（AdamW）
- `weight_decay`：权重衰减
- `seed`：随机种子（影响划分与采样）

### 设备与混合精度
- `device`：`"cuda"` 或 `"cpu"`（也可传 `"cuda:0"` 这类完整字符串）
- `cuda_device`：当 `device="cuda"` 时选择哪张 GPU（0/1/...）
- `amp`：是否启用 AMP（CUDA 下建议 `true`；若出现 NaN/Inf 可设 `false`）

### 训练流程控制（调试/冒烟）
- `max_train_steps`：每个 epoch 最多训练多少个 batch（0 表示不限制）
- `max_test_batches`：评估最多跑多少个 batch（0 表示不限制）

### 保存与可视化
- `save_best`：是否保存测试集 acc 最优的 `best.pth`
- `save_split`：是否保存 `split.json`
- `plot`：是否生成曲线图/ROC/t-SNE（缺少依赖时会跳过部分图）

### LoRA 参数
- `lora_r`：LoRA rank（常见 8/16/32）
- `lora_alpha`：LoRA alpha（常见与 `r` 成比例）
- `lora_dropout`：LoRA dropout

## 依赖提示（给跑代码的人）

- LoRA 需要 `peft`：缺少会直接报错提示安装。
- `roc_curve.png / tsne_visualization.png` 需要 `scikit-learn`；没有的话脚本会自动跳过这些图。
- 画图需要 `matplotlib`；没有的话 `curves.png`/ROC/t-SNE 都会跳过。
