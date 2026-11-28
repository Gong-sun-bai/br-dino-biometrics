# BR：DINO 生物特征识别与参数高效微调实验

本项目汇集基于 DINOv2 / DINOv3 的人脸、指纹生物特征识别实验，重点比较冻结骨干的线性基线、Adapter 和 LoRA 三种迁移方式。当前较完整的训练入口使用本地 DINOv3 ViT-H/16+ 权重，覆盖 SOCOFing 指纹分类、LFW 人脸验证和 CASIA-WebFace 人脸身份分类。

这是实验代码与历史版本的备份仓库，包含不同阶段的实现及第三方参考源码。本文根据现有代码整理运行入口与限制；本次备份整理未执行完整训练，不提供已验证的复现成绩。

## 方法与任务

| 方法 | 可训练部分 | 对应实现 |
| --- | --- | --- |
| 线性基线（Linear Probe） | 冻结 DINOv3 骨干，只训练分类头 | SOCOFing 基线；LFW 基线入口目前存在导入问题 |
| Adapter | 冻结骨干，训练 Transformer 中插入的瓶颈适配器及任务头 | SOCOFing 分类、LFW 双图验证 |
| LoRA | 冻结原始骨干，训练低秩参数及分类/匹配头 | SOCOFing、CASIA-WebFace；LFW 入口目前存在导入问题 |

主要 DINOv3 实验共用 `lora/dinov3_vith16plus.py` 中的本地骨干实现；默认嵌入维度为 1280、深度为 32。LoRA 目标层包括注意力的 `attn.qkv` / `attn.proj` 及 MLP 的 `mlp.w1` / `mlp.w2` / `mlp.w3`。

| 数据集与任务 | 训练入口 | 配置 | 当前说明 |
| --- | --- | --- | --- |
| SOCOFing：线性基线 | `adapter_s/train_base_line.py` | `adapter_s/configs/config_baseline.json` | 冻结骨干的分类基线 |
| SOCOFing：Adapter | `adapter_s/train_adapter.py` | `adapter_s/configs/config_adapter.json` | 指纹分类训练 |
| SOCOFing：LoRA | `adapter_s/train_lora.py` | `adapter_s/configs/config_lora_socofing.json` | 必须显式指定配置，注意输出目录问题 |
| LFW：Adapter 人脸验证 | `adapter/train_adapter_lfw.py` | `adapter/configs/lfw_smoke.json` | 双图输入，输出是否为同一人 |
| LFW：线性基线 | `adapter/train_baseline_lfw.py` | `adapter/configs/lfw_baseline_smoke.json` | 导入内容损坏，暂不作为运行示例 |
| LFW：LoRA 人脸验证 | `adapter/train_lora_lfw.py` | `adapter/configs/lfw_lora_smoke.json` | 内部模块导入路径有误，暂不作为运行示例 |
| CASIA-WebFace：LoRA 身份分类 | `lora/train_lora_dinov3.py` | `lora/config.json` | 从 RecordIO 读取图像与标签 |

SOCOFing 的 `task` 可选择 `binary`（真实/篡改）、`difficulty4`（真实/轻度/中度/重度）或 `identity`（受试者身份分类）。身份分类的 `identity_source` 可选 `real` 或 `all`。篡改任务按受试者分组划分，身份任务在每名受试者内部划分训练/测试样本。

LFW 使用 `pairsDevTrain.txt` / `pairsDevTest.txt` 中的正负配对，属于人脸验证任务；CASIA-WebFace 使用分类标签训练，类别数从 `property` 文件读取。这两类实验的准确率不能直接作为同一任务的成绩比较。

## 目录结构

```text
.
├── adapter/                  # LFW 验证入口、Adapter 模型及早期 SOCOFing 入口
├── adapter_s/                # SOCOFing 基线 / Adapter / LoRA 与配置
├── lora/                     # CASIA-WebFace LoRA、RecordIO 读取及共用 DINOv3 骨干
├── V2_project/               # DINOv2 / 量化 LoRA 的历史实验代码
├── v3_formal/                # 历史训练脚本及随项目保存的第三方源码
│   ├── dinov3/               # Meta DINOv3 参考源码与原许可证
│   └── dinov3-finetune-main/  # DINOv2 / DINOv3 微调参考项目与原许可证
├── environment_BR.yml        # 现有 Linux Conda 环境快照
├── tmp.py                    # 模拟指标与可视化演示，非真实训练结果
├── tmp copy.py               # 历史代码草稿，非完整训练入口
├── docs/                     # GitHub 上传指引与整理记录
├── data/                     # 本地数据集，不进入 Git 备份
├── dinov3-vith/              # 模型 JSON 配置纳入 Git，预训练权重留在本地
├── output/、result/           # 本地实验产物，不进入 Git 备份
└── final_result.zip          # 本地结果压缩包，不进入 Git 备份
```

子目录内的旧 README 保留作历史材料，其中部分路径、入口名称和环境描述已过时。当前入口以本文及实际代码为准。`V2_project/` 和 `v3_formal/` 未作为统一可运行工程整理，其脚本可能依赖其他目录的模块、旧工作目录或本机路径。

## 环境准备

`environment_BR.yml` 是项目随附的完整环境导出快照，记录了 Python 3.9.25、PyTorch 2.8.0、torchvision 0.23.0、PEFT 0.17.1、MXNet 1.9.1 和 NumPy 1.23.5 等版本。它包含 Linux 平台构建与 CUDA 相关软件包，适合作为恢复依据，但尚未在当前机器重建，也未验证所有包版本组合的兼容性。

快照已有明确的依赖冲突：其中 `opencv-python==4.12.0.88` 在 Python ≥ 3.9 时要求 `numpy>=2,<2.3`，与快照锁定的 `numpy==1.23.5` 不兼容，见 [该版本的 PyPI 元数据](https://pypi.org/pypi/opencv-python/4.12.0.88/json)。因此，移除 `prefix` 只能消除原环境目录绑定，不能保证安装成功；恢复时仍需处理依赖冲突并验证 MXNet 等组件。

已安装 Conda 时，可在项目根目录尝试以下恢复方式。临时副本只移除原机器的 `prefix` 字段，并使用独立环境名；不修改原始快照。

```bash
br_env_file="$(mktemp --suffix=.yml)"
sed '/^prefix:/d' environment_BR.yml > "$br_env_file"
conda env create --name BR-backup --file "$br_env_file"
rm -f "$br_env_file"
conda activate BR-backup
```

若安装失败，应根据报错及目标机器的 Python、GPU 驱动、CUDA 条件调整独立环境。`lora/requirements.txt` 是较早的环境记录，包含 PyTorch 2.3.1+cu118、PEFT 0.11.1 等旧版本；它与当前 Conda 快照不同，不能视为可直接叠加安装的统一依赖清单。

SOCOFing / LFW 主要依赖 PyTorch、torchvision、NumPy、Pillow、tqdm、matplotlib、scikit-learn，部分脚本还直接导入 seaborn；LoRA 需要 PEFT，CASIA-WebFace RecordIO 读取需要 MXNet。历史量化实验还使用 transformers、bitsandbytes 等包。

主要训练脚本可在 CUDA 不可用时回退到 CPU，但 ViT-H/16+ 模型较大，CPU 运行可能很慢。即使 `batch_size=1`，也仍需容纳完整骨干、训练激活及保存的 checkpoint；本文不承诺某一显存容量可以完成训练。

进入环境后可先检查 PyTorch 与 CUDA：

```bash
python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA available:", torch.cuda.is_available())'
```

## 数据与权重

数据集和模型权重需自行准备，GitHub 代码备份不会包含这些文件。主要训练入口使用以下布局；路径区分大小写。

```text
data/
├── SOCOFing/
│   ├── Real/
│   └── Altered/
├── LFW/
│   ├── pairsDevTrain.txt
│   ├── pairsDevTest.txt
│   └── lfw_funneled/
│       └── <Person_Name>/<Person_Name>_0001.jpg
└── faces_webface_112x112/
    ├── property
    ├── train.rec
    └── train.idx
dinov3-vith/
└── dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth
```

LFW 也支持在 `data/LFW/` 放置 `lfw-funneled.tgz`，由脚本在 `auto_extract=true` 时解压。CASIA-WebFace 的 `property` 应包含 `类别数,高度,宽度`，例如 `10572,112,112`；实际类别数以数据文件为准。

主要入口需要与本地 ViT-H/16+ 实现匹配的 `.pth` 权重，不能直接用任意 DINOv3 模型文件替换。DINOv3 权重获取方式见随附的 [上游说明](v3_formal/dinov3/README.md#pretrained-models)，使用数据和权重时需遵循各自来源条款。

## 训练与短流程检查

以下为 Bash 示例，均在项目根目录和已激活的 Python 环境中运行。显式覆盖配置中的旧绝对路径；可将相对路径替换为自己的绝对路径。命令行参数覆盖同名配置项。

先生成本次运行标记。重复启动尤其是 SOCOFing LoRA 时，应重新执行这一行，避免复用输出目录。

```bash
br_run_id="$(date +%Y%m%d-%H%M%S)"
```

### SOCOFing 三种方法

以下每条命令仅训练一个 batch，并评估最多两个 batch，用于检查加载、前向、反向与保存流程。`data_usage=0.01` 仍按类别保留样本，实际样本数不一定恰好是总量的 1%。

```bash
# 线性基线
python adapter_s/train_base_line.py \
  --config adapter_s/configs/config_baseline.json \
  --data_root data/SOCOFing \
  --dinov3_pth dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth \
  --output_dir "output/socofing-baseline-$br_run_id" \
  --task identity --identity_source all --data_usage 0.01 \
  --epochs 1 --batch_size 1 --num_workers 0 \
  --max_train_steps 1 --max_test_batches 2

# Adapter
python adapter_s/train_adapter.py \
  --config adapter_s/configs/config_adapter.json \
  --data_root data/SOCOFing \
  --dinov3_pth dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth \
  --output_dir "output/socofing-adapter-$br_run_id" \
  --task identity --identity_source all --data_usage 0.01 \
  --epochs 1 --batch_size 1 --num_workers 0 \
  --max_train_steps 1 --max_test_batches 2

# LoRA：显式指定 configs/ 下的配置，每次使用新的 output_dir
python adapter_s/train_lora.py \
  --config adapter_s/configs/config_lora_socofing.json \
  --data_root data/SOCOFing \
  --dinov3_pth dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth \
  --output_dir "output/socofing-lora-$br_run_id" \
  --task identity --identity_source all --data_usage 0.01 \
  --epochs 1 --batch_size 1 --num_workers 0 \
  --max_train_steps 1 --max_test_batches 2
```

配置中的 `device` / `cuda_device` 控制设备，支持它们的入口也可通过命令行覆盖。正式训练应另建配置，设置合理的轮数、批大小、采样比例，并将 `max_train_steps` / `max_test_batches` 设为 `0` 以取消截断。三种方法比较时应保持数据划分、采样量与评估条件一致。

### LFW Adapter 人脸验证

```bash
python adapter/train_adapter_lfw.py \
  --config adapter/configs/lfw_smoke.json \
  --data_root data/LFW \
  --dinov3_pth dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth \
  --output_dir "output/lfw-adapter-$br_run_id" \
  --data_usage 0.1 --epochs 1 --batch_size 1 --num_workers 0 \
  --max_train_steps 1 --max_test_batches 2
```

### CASIA-WebFace LoRA 身份分类

此入口的参数使用连字符（例如 `--batch-size`），与上述入口的下划线参数不同。相对数据、权重及输出路径按项目根目录解析。

```bash
python -m lora.train_lora_dinov3 \
  --config lora/config.json \
  --data-dir data/faces_webface_112x112 \
  --dinov3-pth dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth \
  --output-dir "lora/output_smoke-$br_run_id" \
  --max-items 64 --epochs 1 --batch-size 1 --num-workers 0
```

CASIA 示例把 RecordIO 记录限制在前 64 条后再划分训练/验证集，不是按身份均衡抽样，也不是正式训练。全量训练需将 `max_items` 设为 `0`，并检查 `val_ratio`、轮数和保存频率。此入口自动选择 CUDA 或 CPU，没有 `--device` 参数。

以上命令是依据源码参数整理的短流程示例，本次未实际执行。数据扫描、完整权重加载与 checkpoint 保存仍可能耗时、占用较多磁盘。两个评估样本不足以衡量模型效果；尤其 LFW 可能只含一个类别，AUC 会被脚本记为 `0` 并跳过 ROC，不能据此解释模型性能。小样本 t-SNE 也可能跳过或打印警告，图表不齐全不等同于训练流程失败。

## 产物与指标

SOCOFing 与 LFW 的输出目录中通常包含运行子目录和以下文件，具体随入口及配置而变化：

| 文件 | 内容 |
| --- | --- |
| `run_args.json` / `split.json` | 参数快照与样本划分；部分入口或开关下不生成 |
| `history.json` | 每轮训练/测试 loss、准确率、Macro-F1 等；部分入口仅在 `plot=true` 时写入 |
| `last.pth` / `best.pth` | checkpoint；SOCOFing 通常按测试准确率、LFW 按测试 AUC 选择 best |
| `curves.png` / `roc_curve.png` / `tsne_visualization.png` | 曲线及可视化，依赖数据量、任务、依赖包和绘图开关 |

这些 `.pth` 可能包含完整骨干参数，并非只有 Adapter / LoRA 增量，文件可能达到数 GiB。`best` 由测试集指标选择，不能作为独立最终测试成绩；严谨评估需要另外保留不参与模型选择的数据集。

CASIA LoRA 使用 PEFT 格式保存 `adapter_epoch{E}/`，同时保存独立的 `head_epoch{E}.pt`；开启验证和 `save_best` 时，会按验证 loss 保存 `adapter_best/`、`head_best.pt`。`metrics.jsonl` 记录训练/验证指标，`plots/` 保存输入样例和曲线等图片。恢复或部署时仍需对应的基础权重、模型配置和任务头。

## 已知限制

- **旧路径与旧说明**：多份 JSON、PowerShell 启动器及历史脚本包含 Windows 路径或 `/home/troy/BR/code/...`。迁移后需覆盖路径；`lora/run_train.ps1` 还硬编码了旧 Python 解释器。部分名为 `smoke` 的配置实际训练多轮且不限制 batch，请使用上文的显式限制。
- **LFW 两个入口尚不可直接运行**：`adapter/train_baseline_lfw.py` 的导入中混入中文文本及损坏的 `roc_auc_score` 名称；`adapter/train_lora_lfw.py` 从不存在的 `adapter_s.lfw_dataset` 导入。备份整理保留这些原始代码，没有修复它们。语法检查通过也不能发现所有此类导入错误。
- **SOCOFing LoRA 默认配置与目录递增**：无参数启动会在旧位置查找配置；应显式使用表中的 `--config`。其运行目录后缀解析有误，可能重复写入 `train_lora1`；每次使用新的 `output_dir`，不要依赖自动递增保护已有产物。
- **布尔配置与可视化**：多个布尔参数采用 `store_true`，配置已为 `true` 时无法靠省略命令行参数关闭；需要修改自己的配置副本。SOCOFing 基线 / Adapter 的 t-SNE 默认 perplexity 为 30，评估样本过少会绘图失败并警告；二分类 ROC 也可能因标签与概率形状不一致而跳过。
- **评估可复现性**：CASIA 目前是记录级随机划分，训练/验证共享带随机增强的数据集实例，验证不属于固定预处理下的独立基准。随机种子、数据比例、旧结果或可视化文件本身都不能证明严格可复现。
- **历史文件与模拟数据**：`tmp.py` 主动构造模拟指标、概率和特征；`tmp copy.py` 是不完整草稿。它们保留为历史源码，不用于报告实验效果。`V2_project/README.md` 与实际残留文件也有差异，不应照搬其中的检测任务说明或运行指令。
- **当前验证范围**：此次整理侧重代码备份、文件过滤和文档准确性，未完成环境重建、所有入口导入检查、GPU 冒烟或全量训练验证。

## 第三方来源与许可证

以下目录包含随项目保存的第三方源码，可能已有本地调整，不声明与上游当前版本完全一致。备份应保留其版权声明和许可证：

| 本地目录 | 上游来源 | 随附许可证 |
| --- | --- | --- |
| `v3_formal/dinov3/` | [Meta / facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | [DINOv3 License](v3_formal/dinov3/LICENSE.md) |
| `v3_formal/dinov3-finetune-main/` | [Rob van Gastel / dinov3-finetune](https://github.com/robvangastel/dinov3-finetune) | [MIT License](v3_formal/dinov3-finetune-main/LICENSE) |

历史 DINOv2 实验使用 Meta 的模型，相关来源见 [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)。数据、权重及第三方源码各自保留原有条款；本次整理不为整个混合实验仓库新增统一开源许可证，也不将子目录 README 中的 MIT 描述扩展为全仓库授权。

## GitHub 代码备份

本仓库按**私有代码备份**准备，保留自编源码、配置、环境快照、历史草稿、必要文档及第三方源码/许可证。根 `.gitignore` 排除数据集、预训练权重、训练 checkpoint、各级实验输出/结果、日志、缓存、压缩包和本地凭据等；不会删除本机已有文件。

因此，从 GitHub 克隆只能恢复纳入版本控制的代码和文档，不能恢复约 24 GiB 的本地实验工作目录。数据、基础权重和需要保留的实验产物应另行备份。本次不配置 Git LFS，也不自动创建远程仓库或执行推送。

创建空的私有 GitHub 仓库、认证、首次提交、推送及恢复检查的完整操作见 [GitHub 上传与恢复指引](docs/github-upload.md)。文档整理记录见 [更新记录](docs/更新记录.md)。
