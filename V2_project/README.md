# DINOv2-Giant Face Detection with LoRA & QLoRA

本项目使用 Meta 的 **DINOv2-Giant (1.1B 参数)** 视觉大模型作为骨干网络，通过 **LoRA (Low-Rank Adaptation)** 技术和 **QLoRA (4-bit 量化)** 优化，在消费级显卡（如 6GB 显存）上实现高效的人脸检测微调。

## 项目特性

- **超大规模模型**: 基于 1.1B 参数的 DINOv2-giant，拥有极强的特征提取能力。
- **显存优化**: 
  - 使用 **4-bit (NF4)** 量化加载模型（针对 6GB-12GB 显存）。
  - 采用 **8-bit AdamW** 优化器。
  - 支持 **梯度检查点 (Gradient Checkpointing)** 和 **梯度累加**。
  - **注意**：如果你的显存非常充裕（如 A100 80GB 或多卡环境），可以在 `model.py` 中关闭 `load_in_4bit=True` 以获得更高的训练精度。
- **数据集**: 自动集成 **WIDER FACE** 专业人脸检测数据集。
- **可视化**: 训练完成后自动生成训练与验证集的 Loss 曲线图。

## 环境要求

- Windows / Linux
- NVIDIA GPU (建议显存 >= 6GB)
- Python 3.8+
- CUDA 11.7+

### 安装依赖

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers peft bitsandbytes accelerate matplotlib tqdm
```

## 项目结构

- `model.py`: 定义 `DINOv2LoRAFaceDetector` 模型架构，包含 LoRA 配置和检测头。
- `dataset.py`: WIDER FACE 数据集的包装类，负责图像预处理和标签转换。
- `train.py`: 主训练脚本，包含训练/验证循环、损失计算和可视化逻辑。
- `inference.py`: 推理脚本，用于测试训练好的模型效果。
- `dinov2-giant/`: (需手动下载) 存放 DINOv2 预训练权重的文件夹。

## 使用说明

### 1. 准备权重
由于模型较大，建议手动下载 DINOv2-giant 权重并放入 `dinov2-giant` 文件夹中。确保包含 `config.json` 和 `model.safetensors`。

### 2. 开始训练
运行以下命令开始训练：
```bash
python train.py
```
- 首次运行会自动下载 WIDER FACE 数据集到 `data/` 目录。
- 训练结果（模型权重和 Loss 图）将保存在 `output/` 文件夹。

### 3. 调整配置
在 `train.py` 中可以修改以下参数：
- `batch_size`: 物理批大小。若显存溢出，请调小此值。
- `lr`: 学习率，默认 `3e-4`。
- `epochs`: 训练轮数。

## 训练产出
- **`output/face_detector_final.pth`**: 训练好的 LoRA 权重和检测头权重。
- **`output/training_loss.png`**: 训练过程中的损失下降曲线。

## 许可证
本项目遵循 MIT 许可证。DINOv2 权重遵循 Meta 的 Apache 2.0 许可证。
