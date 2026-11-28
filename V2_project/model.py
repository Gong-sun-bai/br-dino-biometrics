import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

class FaceDetectionHead(nn.Module):
    """
    一个简单的检测头，用于从 ViT 的 patch tokens 中预测边界框和置信度。
    这里我们假设每个 patch 预测一个边界框。
    """
    def __init__(self, embed_dim, num_classes=1):
        super().__init__()
        # 预测置信度 (objectness)
        self.cls_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, num_classes)
        )
        # 预测边界框 [x_center, y_center, width, height] (归一化坐标)
        self.bbox_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 4),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [batch_size, num_patches, embed_dim]
        cls_logits = self.cls_head(x) # [batch_size, num_patches, 1]
        bbox_preds = self.bbox_head(x) # [batch_size, num_patches, 4]
        return cls_logits, bbox_preds

class DINOv2LoRAFaceDetector(nn.Module):
    def __init__(self, model_name=r"d:\生物特征识别课设\code\dinov2-giant", r=16, lora_alpha=16, lora_dropout=0.05):
        super().__init__()
        
        # 1. 配置 4-bit 量化 (QLoRA) 以适应 6GB 显存
        print(f"Loading backbone with 4-bit quantization: {model_name}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        # 2. 加载预训练的 DINOv2 骨干网络
        self.backbone = AutoModel.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto"
        )
        self.embed_dim = self.backbone.config.hidden_size
        
        # 3. 为量化训练准备模型
        self.backbone = prepare_model_for_kbit_training(self.backbone)
        
        # 4. 配置 LoRA
        target_modules = ["query", "key", "value", "dense"]
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            modules_to_save=None
        )
        
        # 5. 应用 LoRA
        self.backbone = get_peft_model(self.backbone, lora_config)
        self.backbone.print_trainable_parameters()
        
        # 6. 添加检测头
        # DINOv2-giant 的 patch 大小通常是 14x14
        self.detection_head = FaceDetectionHead(self.embed_dim)

    def forward(self, pixel_values):
        # 提取特征
        outputs = self.backbone(pixel_values=pixel_values)
        
        # 获取 patch tokens (排除 [CLS] token)
        # DINOv2 的 outputs.last_hidden_state 包含 [CLS] + patches
        patch_tokens = outputs.last_hidden_state[:, 1:, :]
        
        # 通过检测头
        cls_logits, bbox_preds = self.detection_head(patch_tokens)
        
        return {
            "cls_logits": cls_logits,
            "bbox_preds": bbox_preds
        }

if __name__ == "__main__":
    # 测试模型初始化
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DINOv2LoRAFaceDetector().to(device)
    
    # 模拟输入 [batch, channels, height, width]
    # DINOv2 默认输入大小通常是 224x224 或更高
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    output = model(dummy_input)
    
    print(f"Classification logits shape: {output['cls_logits'].shape}")
    print(f"Bbox predictions shape: {output['bbox_preds'].shape}")
