import torch
import cv2
import numpy as np
from PIL import Image
from model import DINOv2LoRAFaceDetector
from torchvision.transforms import v2

def inference(image_path, model_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = 224
    
    # 1. 加载模型 (推理时也建议使用 4-bit 以节省显存)
    model = DINOv2LoRAFaceDetector().to(device)
    if model_path:
        # 这里需要加载保存的 LoRA 和 Head 权重
        # model.load_state_dict(torch.load(model_path))
        pass
    model.eval()
    
    # 2. 预处理
    transform = v2.Compose([
        v2.Resize((img_size, img_size)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # 3. 推理
    with torch.no_grad():
        output = model(input_tensor)
        cls_logits = output["cls_logits"].sigmoid() # [1, num_patches, 1]
        bbox_preds = output["bbox_preds"] # [1, num_patches, 4]
        
    # 4. 后处理 (简单的阈值过滤)
    threshold = 0.5
    cls_scores = cls_logits[0, :, 0]
    keep_indices = torch.where(cls_scores > threshold)[0]
    
    results = []
    for idx in keep_indices:
        score = cls_scores[idx].item()
        bbox = bbox_preds[0, idx].cpu().numpy() # [cx, cy, w, h]
        
        # 转换回像素坐标
        cx, cy, w, h = bbox
        x1 = (cx - w/2) * orig_w
        y1 = (cy - h/2) * orig_h
        x2 = (cx + w/2) * orig_w
        y2 = (cy + h/2) * orig_h
        
        results.append({
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "score": score
        })
        
    return results

if __name__ == "__main__":
    # 示例用法
    # results = inference("test_face.jpg")
    # print(results)
    pass
