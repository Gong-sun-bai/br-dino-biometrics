# adapter (SOCOFing)

本目录提供两类任务：
- **tamper detection（篡改检测）**：`task=binary`（real vs altered）或 `task=difficulty4`（real/easy/medium/hard）
- **identity classification（身份识别）**：`task=identity`（按 `subject_id` 分类）

## 0) config 字段说明（`adapter/configs/socofing_smoke.json`）

- `data_root`: SOCOFing 根目录（包含 `Real/` 和 `Altered/`）
- `dinov3_pth`: DINOv3 预训练权重 `.pth` 路径
- `output_dir`: 输出父目录；每次运行会自动创建 `train1/train2/...` 子目录写入结果
- `task`: 训练任务
	- `binary`: 二分类（`real` vs `altered`）
	- `difficulty4`: 四分类（`real/altered_easy/altered_medium/altered_hard`）
	- `identity`: 身份识别（按 `subject_id` 多分类）
- `identity_source`: 仅在 `task=identity` 时生效
	- `real`: 只用 `Real/` 做身份识别（样本更少、更干净）
	- `all`: 用 `Real + Altered` 做身份识别（样本更多、但更难）

- `img_size`: 输入图片尺寸（会做 resize/crop 到该尺寸）；越大越吃显存
- `batch_size`: batch 大小；越大越吃显存（OOM 优先调小它）
- `num_workers`: DataLoader 进程数（Windows 常用 0/2/4；不稳定就用 0）

- `epochs`: 训练轮数
- `lr`: 学习率（AdamW）
- `weight_decay`: 权重衰减（AdamW）

- `seed`: 随机种子（用于划分与训练随机性）
- `test_ratio`: 测试集比例（例如 0.2 表示 80% 训练 / 20% 测试）

- `adapter_dim`: adapter bottleneck 维度（越大参数越多、略更吃显存）
- `adapter_dropout`: adapter 内 dropout

- `amp`: 是否开启混合精度（GPU 建议 `true`，通常更省显存）
- `device`: `cuda` / `cuda:0` / `cpu`

- `save_best`: 是否额外保存 `best.pth`（按测试集 `acc1` 最好）
- `save_split`: 是否写出 `split.json`（记录本次 train/test 列表，便于复现）；不想保存就设为 `false`

- `max_train_steps`: 每个 epoch 最多训练多少个 batch（0=不限制，smoke 用）
- `max_test_batches`: 评估时最多跑多少个 batch（0=不限制，smoke 用）

- `plot`: 是否输出 `curves.png`（loss/acc 曲线；没装 matplotlib 会自动跳过）

## 1) 生成/使用配置

- 唯一配置文件：`adapter/configs/socofing_smoke.json`
	- 改 `task` 即可切换任务：`binary`/`difficulty4`/`identity`
- 你也可以生成模板：

```powershell
D:\anconda\envs\lora\python.exe e:\生物课设\adapter\train_adapter_socofing.py --write_default_config e:\生物课设\adapter\configs\socofing_default.json
```

## 2) 训练（从 config 启动）

```powershell
D:\anconda\envs\lora\python.exe e:\生物课设\adapter\train_adapter_socofing.py --config e:\生物课设\adapter\configs\socofing_smoke.json
```

身份识别：把配置里的 `"task"` 改成 `"identity"`（可选再改 `"identity_source"`）。

输出目录里会生成：
- `trainX/`: 每次运行自动新建一个运行目录（train1/train2/…），本次训练的所有文件都在里面
- `split.json`: 本次运行的划分清单（可复现/可对照/方便之后评估或复现实验）；如不想保存，配置里加 `"save_split": false`
- `history.json`: 每个 epoch 的 train/test loss/acc
- `curves.png`: loss/acc 曲线图（若安装了 matplotlib 且 `plot=true`）
- `last.pth`/`best.pth`: checkpoint

---

# adapter (LFW 人脸匹配)

本任务是 **face verification（人脸匹配/验证）**：输入两张人脸，输出是否同一人（`match` / `non-match`）。

数据目录：`data/lfw/`
- `pairsDevTrain.txt` / `pairsDevTest.txt`
- `lfw-funneled.tgz`（首次可不手动解压，脚本支持 `auto_extract=true` 自动解压到 `lfw_funneled/`）

配置文件：`adapter/configs/lfw_smoke.json`

训练：

```powershell
D:\anconda\envs\lora\python.exe e:\生物课设\adapter\train_adapter_lfw.py --config e:\生物课设\adapter\configs\lfw_smoke.json
```

输出目录会生成：
- `curves.png`: loss/acc + F1/AUC
- `roc_curve.png`: ROC 曲线
- `tsne_visualization.png`: 基于 pair feature 的 t-SNE
