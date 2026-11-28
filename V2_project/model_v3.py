import torch
import torch.nn as nn
from transformers import AutoModel, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import os

class DINOv3LoRAClassifier(nn.Module):
    def __init__(self, model_path, num_classes, r=16, lora_alpha=32):
        super().__init__()
        
        # 1. 配置 4-bit 量化 (QLoRA) - 核心省显存配置
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        # 2. 加载 DINOv3 骨干网络
        print(f"正在加载 DINOv3 权重: {model_path} ... (这可能需要 1-2 分钟，请稍候)")
        # 检查是否需要转换权重格式
        bin_path = os.path.join(model_path, "pytorch_model.bin")
        if not os.path.exists(bin_path):
            print("检测到原始 .pth 权重，正在转换为 transformers 格式...")
            from convert_v3 import convert_meta_to_hf
            pth_files = [f for f in os.listdir(model_path) if f.endswith(".pth")]
            if not pth_files:
                raise FileNotFoundError(f"在 {model_path} 中未找到 .pth 文件")
            convert_meta_to_hf(os.path.join(model_path, pth_files[0]), bin_path)

        try:
            self.backbone = AutoModel.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map={"": 0},  # 强制加载到 GPU 0，减少内存占用
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                local_files_only=True
            )
            print("DINOv3 骨干网络加载成功！")
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("尝试基础加载方式...")
            self.backbone = AutoModel.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
        
        # 动态获取隐藏层维度 (ViT-H+ 通常是 1280)
        self.embed_dim = self.backbone.config.hidden_size
        
        # 3. 为量化训练准备
        self.backbone = prepare_model_for_kbit_training(self.backbone)
        
        # 4. 配置 LoRA
        # 针对 ViT 架构，通常作用于 query, key, value 和最后的 dense 层
        target_modules = ["query", "key", "value", "dense"]
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
        )
        
        # 5. 应用 LoRA
        self.backbone = get_peft_model(self.backbone, lora_config)
        
        # 5.5 初始化位置编码 (解决 DINOv3 RoPE 与 HF 架构不匹配导致的 NaN)
        self._init_pos_embed()
        
        # 6. 分类头 (针对 CASIA-WebFace 的人脸识别)
        self.classifier = nn.Linear(self.embed_dim, num_classes)

    def _init_pos_embed(self):
        """使用 Sin-Cos 初始化位置编码，防止随机初始化导致的训练不稳定"""
        try:
                import numpy as np

                def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=True):
                    # 1. 生成坐标网格
                    grid_h = np.arange(grid_size, dtype=np.float32)
                    grid_w = np.arange(grid_size, dtype=np.float32)
                    grid = np.meshgrid(grid_w, grid_h)  # [grid_size, grid_size]
                    grid = np.stack(grid, axis=0)
                    grid = grid.reshape([2, 1, grid_size, grid_size])
                    
                    # 2. 计算 Sin-Cos 编码
                    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
                    if cls_token:
                        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
                    return pos_embed

                def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
                    # 纵向和横向各分一半维度
                    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
                    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
                    return np.concatenate([emb_h, emb_w], axis=1)

                def get_1d_sincos_pos_embed_from_grid(embed_dim, grid):
                    omega = np.arange(embed_dim // 2, dtype=np.float32)
                    omega /= (embed_dim / 2.)
                    omega = 1. / (10000**omega)
                    grid = grid.reshape(-1)
                    out = np.einsum('m,d->md', grid, omega)
                    return np.concatenate([np.sin(out), np.cos(out)], axis=1)

                # 针对 224x224 分辨率, Patch 16 -> 14x14 = 196
                # hidden_size = 1280
                pe = get_2d_sincos_pos_embed(self.embed_dim, 14, cls_token=True)
                pe_torch = torch.from_numpy(pe).float().unsqueeze(0) # [1, 197, 1280]
                
                # 3. 定位并注入权重 (考虑到 LoRA 结构)
                target_model = self.backbone.base_model.model
                if hasattr(target_model.embeddings, "position_embeddings"):
                    target_layer = target_model.embeddings.position_embeddings
                    # 将 PE 移动到正确的设备 (GPU) 并赋值
                    target_layer.data.copy_(pe_torch.to(target_layer.device))
                    print(f"✅ 位置编码已通过 Sin-Cos 算法成功初始化 (维度: {pe_torch.shape})")
                
        except Exception as e:
            print(f"❌ 位置编码补丁失败: {e}")

    def forward(self, x):
        outputs = self.backbone(x)
        # 使用 [CLS] token 的特征进行分类
        # DINOv2/v3 的输出通常包含 last_hidden_state
        cls_feature = outputs.last_hidden_state[:, 0, :] 
        logits = self.classifier(cls_feature)
        return logits
