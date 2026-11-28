import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import LoRA
from .linear_decoder import LinearClassifier
from .fpn_decoder import FPNDecoder

class DINOEncoderLoRA(nn.Module):
    def __init__(self, encoder, r: int = 3, emb_dim: int = 1280, use_lora: bool = False, img_dim: tuple = (112, 112)):
        super().__init__()
        self.encoder = encoder
        self.use_lora = use_lora
        
        # 冻结主干
        for param in self.encoder.parameters():
            param.requires_grad = False

        # 【核心修正】：只做归一化，不接 Linear 层
        self.feature_norm = nn.LayerNorm(emb_dim)

        # LoRA 注入逻辑保持不变... (此处略)
        if self.use_lora:
            self.lora_layers = list(range(len(self.encoder.blocks)))
            self.w_a = nn.ModuleList() # 使用 ModuleList 确保参数被注册
            self.w_b = nn.ModuleList()

            for i, block in enumerate(self.encoder.blocks):
                w_qkv_linear = block.attn.qkv
                dim = w_qkv_linear.in_features

                w_a_q, w_b_q = self._create_lora_layer(dim, r)
                w_a_v, w_b_v = self._create_lora_layer(dim, r)

                self.w_a.extend([w_a_q, w_a_v])
                self.w_b.extend([w_b_q, w_b_v])

                # 假设 LoRA 类已经在您的环境中定义好
                block.attn.qkv = LoRA(
                    w_qkv_linear,
                    w_a_q,
                    w_b_q,
                    w_a_v,
                    w_b_v,
                )
            self._reset_lora_parameters()

    def _create_lora_layer(self, dim: int, r: int):
        w_a = nn.Linear(dim, r, bias=False)
        w_b = nn.Linear(r, dim, bias=False)
        return w_a, w_b
    
    def _reset_lora_parameters(self) -> None:
        for m in self.w_a:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        for m in self.w_b:
            nn.init.zeros_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature = self.encoder.forward_features(x)
        # 获取 DINO 的原始 1280 维 CLS Token
        cls_token = feature["x_norm_clstoken"] 
        # 归一化后返回，此时输出是 1280 维
        return self.feature_norm(cls_token)

    def save_parameters(self, filename: str) -> None:
        save_dict = {}
        if self.use_lora:
            # 仅保存 LoRA 的 A 和 B 矩阵，节省空间
            save_dict["w_a"] = self.w_a.state_dict()
            save_dict["w_b"] = self.w_b.state_dict()
        
        # 【关键修改】：保存归一化层，而不是已删除的 decoder
        if hasattr(self, "feature_norm"):
            save_dict["feature_norm"] = self.feature_norm.state_dict()
            
        torch.save(save_dict, filename)
        logging.info(f"成功保存权重至: {filename}")

    def load_parameters(self, filename: str) -> None:
        state_dict = torch.load(filename, map_location='cuda')
        if self.use_lora and "w_a" in state_dict:
            self.w_a.load_state_dict(state_dict["w_a"])
            self.w_b.load_state_dict(state_dict["w_b"])
            
        # 【关键修改】：同步加载逻辑
        if "feature_norm" in state_dict and hasattr(self, "feature_norm"):
            self.feature_norm.load_state_dict(state_dict["feature_norm"])
        logging.info(f"成功加载权重: {filename}")

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        # 为了评估时调用一致
        return self.forward(x)


class DINOEncoderLoRA_old(nn.Module):
    def __init__(
        self,
        encoder,
        r: int = 3,
        emb_dim: int = 1024,
        n_classes: int = 1000,
        use_lora: bool = False,
        use_fpn: bool = False, # 在分类任务中通常设为 False
        img_dim: tuple[int, int] = (224, 224),
    ):
        super().__init__()
        # 确保图像尺寸符合 patch_size
        patch_size = getattr(encoder, "patch_size", 16)
        assert img_dim[0] % patch_size == 0, "Wrong input shape for patches"
        assert r > 0

        self.emb_dim = emb_dim
        self.img_dim = img_dim
        self.use_lora = use_lora
        self.use_fpn = use_fpn
        self.n_classes = n_classes

        self.encoder = encoder
        # 冻结主干网络参数
        for param in self.encoder.parameters():
            param.requires_grad = False

        # --- 分类器部分修改 ---
        # 如果是分类任务，通常不需要 FPN 或复杂的 Patch 解码器
        # 我们直接接一个线性分类头映射 CLS token 到类别数
        if self.use_fpn:
            # 仅保留兼容性，实际上分类任务不建议开启
            from dino_finetune import FPNDecoder 
            self.decoder = FPNDecoder(
                emb_dim,
                inter_layers=4,
                out_channels=128,
                patch_h=int(img_dim[0] / patch_size),
                patch_w=int(img_dim[1] / patch_size),
                n_classes=n_classes,
            )
        else:
            # 标准分类头：LayerNorm + Linear
            self.decoder = nn.Sequential(
                nn.LayerNorm(emb_dim),
                nn.Linear(emb_dim, n_classes)
            )

        # --- LoRA 注入部分 ---
        if self.use_lora:
            self.lora_layers = list(range(len(self.encoder.blocks)))
            self.w_a = nn.ModuleList() # 使用 ModuleList 确保参数被注册
            self.w_b = nn.ModuleList()

            for i, block in enumerate(self.encoder.blocks):
                w_qkv_linear = block.attn.qkv
                dim = w_qkv_linear.in_features

                w_a_q, w_b_q = self._create_lora_layer(dim, r)
                w_a_v, w_b_v = self._create_lora_layer(dim, r)

                self.w_a.extend([w_a_q, w_a_v])
                self.w_b.extend([w_b_q, w_b_v])

                # 假设 LoRA 类已经在您的环境中定义好
                block.attn.qkv = LoRA(
                    w_qkv_linear,
                    w_a_q,
                    w_b_q,
                    w_a_v,
                    w_b_v,
                )
            self._reset_lora_parameters()

    def _create_lora_layer(self, dim: int, r: int):
        w_a = nn.Linear(dim, r, bias=False)
        w_b = nn.Linear(r, dim, bias=False)
        return w_a, w_b

    def _reset_lora_parameters(self) -> None:
        for m in self.w_a:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        for m in self.w_b:
            nn.init.zeros_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        针对人脸分类任务修改的 Forward
        """
        if self.use_fpn:
            # 如果强制开启 FPN（不推荐用于简单分类）
            features = self.encoder.get_intermediate_layers(x, n=4, reshape=True)
            logits = self.decoder(features)
            # 分类任务需要进行全局平均池化
            if len(logits.shape) == 4: # [B, C, H, W]
                logits = F.adaptive_avg_pool2d(logits, (1, 1)).flatten(1)
        else:
            # 标准 DINOv2/v3 特征提取
            feature = self.encoder.forward_features(x)
            
            # 【核心修改】：人脸识别使用 CLS Token
            # DINOv3 输出字典包含 'x_norm_clstoken'
            cls_token = feature["x_norm_clstoken"] # [Batch, Emb_Dim]
            
            # 通过分类头
            logits = self.decoder(cls_token) # [Batch, N_Classes]

        # 【核心修改】：移除分割专用的插值操作（F.interpolate）
        return logits

    def save_parameters(self, filename: str) -> None:
        save_dict = {}
        if self.use_lora:
            save_dict["w_a"] = self.w_a.state_dict()
            save_dict["w_b"] = self.w_b.state_dict()
        save_dict["decoder"] = self.decoder.state_dict()
        torch.save(save_dict, filename)

    def load_parameters(self, filename: str) -> None:
        state_dict = torch.load(filename)
        if self.use_lora and "w_a" in state_dict:
            self.w_a.load_state_dict(state_dict["w_a"])
            self.w_b.load_state_dict(state_dict["w_b"])
        if "decoder" in state_dict:
            self.decoder.load_state_dict(state_dict["decoder"])
