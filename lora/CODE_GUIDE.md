# 代码说明（CASIA RecordIO + DINOv3 LoRA）

本文档用于帮助你快速读懂 `lora/` 下三个核心文件：

- `casia_recordio.py`：数据读取（CASIA-WebFace RecordIO）
- `dinov3_vith16plus.py`：DINOv3 ViT-H/16+ 模型骨干（严格加载你本地 `.pth`）
- `train_lora_dinov3.py`：训练入口（LoRA 注入、训练/验证、保存、记录指标/出图）

---

## 1) `casia_recordio.py`（CASIA-WebFace RecordIO 数据集）

### 目标

把 `data/archive/casia-webface/train.rec` + `train.idx` 里的图片与标签读出来，变成 PyTorch 的 `Dataset`：返回 `(image_tensor, label_int)`。

### 主要结构

- `CasiaProperty`（dataclass）
  - 保存 `property` 文件解析出的信息：类别数、图像大小。

- `parse_casia_property(path)`
  - 读取 `property`（内容类似 `10572,112,112`）。
  - 输出 `CasiaProperty(num_classes=10572, height=112, width=112)`。

- `CasiaWebFaceRecordIO(Dataset)`
  - `__init__(rec_path, idx_path, transform, max_items, skip_invalid, show_progress)`
    - **NumPy 兼容补丁**：mxnet 1.x 可能会访问 `np.bool/np.object` 等旧别名；这里在运行时补齐别名，避免你升级/降级包。
    - **Windows 多进程兼容**：
      - 不能在 Dataset 里长期持有 `mxnet` 模块对象或打开的 RecordIO 句柄（`num_workers>0` 时会 spawn + pickle，导致 `cannot pickle 'module' object`）。
      - 这里把 `self._rec/self._mx/self._recordio` 设计为 **懒加载**（每个 worker 进程各自初始化）。
    - **keys 索引列表**：
      - 主进程先打开一次 `MXIndexedRecordIO`，拿到所有 `rec.keys`。
      - `max_items`：
        - `None` 表示全量
        - 传入 N 表示只取前 N 条（调试/冒烟用）。
    - `skip_invalid`：
      - 对前 2000 条做轻量扫描，过滤掉 `header.flag != 0` 的特殊记录。
      - `show_progress=True` 时用 `tqdm` 显示 `recordio scan` 进度条（启动阶段更直观）。

  - `_import_mxnet_recordio()`
    - 集中处理 mxnet 导入 + NumPy 兼容补丁。

  - `_ensure_open()`
    - 在当前进程里懒加载打开 RecordIO reader（只会打开一次）。

  - `__getstate__()`
    - 关键：让 Dataset 在 Windows spawn 时可 pickle。
    - 会把 `_rec/_mx/_recordio` 置空，worker 里会再次 `_ensure_open()`。

  - `__getitem__(index)`
    - `read_idx(k)` -> `recordio.unpack` 得到 `header` + `img_buf`。
    - `mx.image.imdecode(img_buf)` 解码成图。
    - 转成 PIL，再过 `transform`（在训练脚本里提供）。

### 你最常改的点

- 如果觉得启动慢：优先把 `config.json` 里的 `num_workers` 调小（Windows 上 0/2 更稳）。
- 调试时建议：`max_items=64` 或更小快速冒烟。

---

## 2) `dinov3_vith16plus.py`（DINOv3 ViT-H/16+ 骨干）

### 目标

实现一个**能严格加载你本地权重** `dinov3/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth` 的 DINOv3 ViT-H/16+ backbone。

该文件只做 backbone，输出 CLS embedding（维度 1280），不包含分类头。

### 主要结构

- `Dinov3ViTConfig`
  - 模型超参（默认 112 输入，patch=16，embed_dim=1280，depth=32，heads=16）。

- `PatchEmbed`
  - 用 `Conv2d(kernel=stride=patch_size)` 实现 patchify。
  - 输出：
    - tokens: `(B, N, C)`
    - grid_size: `(H/patch, W/patch)` 用于 2D RoPE。

- `LinearWithBiasMask(nn.Linear)`
  - 这是为了**兼容 checkpoint 里的 `attn.qkv.bias_mask`**。
  - 继承 `nn.Linear` 的原因：PEFT LoRA 只支持对 `nn.Linear` 等模块注入；继承后 `attn.qkv` 可以被 LoRA 注入。

- `RoPE2D`
  - 为 patch tokens 施加 2D Rotary Position Embedding。
  - checkpoint 里有 `rope_embed.periods`（按 head 的参数），这里按它构造频率（启发式实现，保证可加载/可微调）。
  - `apply_to_qk(q, k, grid_size, prefix_tokens)`：只对 patch tokens 做 RoPE，不对前缀 tokens（cls + storage）做。

- `Attention`
  - `qkv = LinearWithBiasMask(dim, 3*dim)` + `proj = nn.Linear(dim, dim)`。
  - forward 接收 `rope: RoPE2D`（注意：RoPE 由顶层 `Dinov3ViTH16Plus.rope_embed` 持有，避免 state_dict 里出现 blocks.* 重复键）。

- `SwiGLU`
  - 对应 checkpoint 里的 `mlp.w1/w2/w3`。

- `Block`
  - 标准 Transformer block：
    - `norm1 -> attn -> layerscale(ls1) -> residual`
    - `norm2 -> mlp(SwiGLU) -> layerscale(ls2) -> residual`

- `Dinov3ViTH16Plus`
  - 参数：
    - `cls_token`、`storage_tokens(4个)`、`mask_token`
  - `forward_features(x)`：
    1) patch embed
    2) 拼接 `[cls, storage(4), patch_tokens]`
    3) 过 32 个 block
    4) 最后 `norm`
    5) 返回 `CLS embedding`：`(B, 1280)`
  - `load_pretrained(pth_path, strict=True)`：严格加载 checkpoint。

### 你最常改的点

一般不建议改这里；LoRA 的 target_modules 是按这里的模块命名写死的（在训练脚本里），随意改名会影响 LoRA 注入。

---

## 3) `train_lora_dinov3.py`（训练入口：LoRA + 分类头 + 记录/出图）

### 目标

- 用户只改 `lora/config.json`，然后直接运行：
  - `python lora/train_lora_dinov3.py`
- 自动完成：
  - 读 RecordIO 数据集
  - 加载 DINOv3 权重
  - 注入 LoRA（冻结骨干，只训练 LoRA + head）
  - 训练/验证
  - 保存 adapter/head
  - 写指标到 `metrics.jsonl` 并输出曲线图

### 顶部工具函数（可视化/记录）

- `IMAGENET_MEAN/STD`：训练时用的归一化参数。
- `_denorm(img)`：把归一化后的 tensor 反归一化到 0..1，方便画图。
- `_save_image_grid(images, path, nrow, title)`：保存一个 batch 的样例网格图（`sample_batch.png`）。
- `_write_jsonl(path, obj)`：写训练指标到 `metrics.jsonl`。
- `_plot_curves(metrics, out_png)`：从内存中的 metrics 画 `curves.png`。

### 配置与参数解析

- `config.json` 默认路径：**脚本同目录** `lora/config.json`。
- 逻辑顺序：
  1) `default_cfg`（代码内默认）
  2) 如果 `config.json` 存在，则用文件配置覆盖默认
  3) 命令行参数再覆盖文件配置

- `_resolve_under_root()`：
  - 把 `data_dir/dinov3_pth/output_dir` 这类相对路径按工作区根目录解析，减少“当前目录不同导致找不到文件”的问题。

### 数据准备部分

- `parse_casia_property()` 读出：类别数（num_classes=10572）和输入分辨率（112）。
- `build_transforms()`：
  - `RandomResizedCrop + RandomHorizontalFlip + Normalize`。
- `CasiaWebFaceRecordIO(..., show_progress=True)`：
  - 初始化时会显示 recordio scan（如果开启 `skip_invalid`）。

- `split_indices(n, val_ratio, seed)`：随机切分训练/验证。

### 模型构建部分

- `Dinov3ViTH16Plus`：加载 `.pth` 权重。
- `apply_lora(backbone, r, alpha, dropout)`：
  - 先冻结 backbone 参数
  - 用 PEFT 对以下模块注入 LoRA：
    - `attn.qkv`, `attn.proj`, `mlp.w1`, `mlp.w2`, `mlp.w3`
- `Dinov3FaceClassifier(backbone, head)`：
  - 训练时实际优化的是：LoRA + 线性分类头 `head`。

### 训练循环（你最关心的部分）

训练循环在 `for epoch in range(cfg.epochs):` 内，核心点：

- `tqdm`：每个 epoch 有 batch 进度条。
- AMP：
  - `GradScaler + autocast`（`no_amp=true` 时关闭）。
- `grad_accum`：
  - `loss / grad_accum` 回传
  - 每 `grad_accum` 个 step 才 `optimizer.step()` 一次。
- `grad_clip_norm`：
  - 如果开启，会先 `unscale_` 再 `clip_grad_norm_`。
- 指标记录：
  - step 级：`loss/lr/grad_norm` 写入 `metrics.jsonl` 并用于画图。

### 验证与额外可视化

如果 `val_ratio>0`：
- 每 epoch 末做 `evaluate()` 得到 `val_loss/val_acc1`。
- 保存 `emb_norm_hist_epoch{E}.png`：
  - 从一个 val batch 里取 CLS embedding，画 norm 分布直方图。

每个 epoch 都会尝试更新一次 `plots/curves.png`。

### 保存权重（你问的“在哪里调”）

- 每个 epoch 末会判断 `should_save`：
  - `save_every_epochs` 控制保存频率
  - 最后一轮一定会保存

输出：
- `output_dir/adapter_epoch{E}/`（LoRA adapter）
- `output_dir/head_epoch{E}.pt`（分类头）

如果 `save_best=true` 且有验证集：
- 按最小 `val_loss` 保存 best：
  - `output_dir/adapter_best/`
  - `output_dir/head_best.pt`

---

## 建议阅读顺序

1. 先看 `train_lora_dinov3.py`：把整体流程跑通（数据->模型->LoRA->训练->保存->出图）
2. 再看 `casia_recordio.py`：理解 RecordIO 如何读图、为何要懒加载（Windows 多进程）
3. 最后看 `dinov3_vith16plus.py`：理解 backbone 的 token 拼接、RoPE、block 结构与 checkpoint 对齐
