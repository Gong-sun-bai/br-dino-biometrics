import torch
import os

def convert_meta_to_hf(input_path, output_path):
    print(f"正在转换模型: {input_path} -> {output_path}")
    state_dict = torch.load(input_path, map_location="cpu")
    if "model" in state_dict:
        state_dict = state_dict["model"]
    
    new_state_dict = {}
    
    # 基础映射
    mapping = {
        "cls_token": "embeddings.cls_token",
        "mask_token": "embeddings.mask_token",
        "pos_embed": "embeddings.position_embeddings",
        "patch_embed.proj.weight": "embeddings.patch_embeddings.projection.weight",
        "patch_embed.proj.bias": "embeddings.patch_embeddings.projection.bias",
        "norm.weight": "layernorm.weight",
        "norm.bias": "layernorm.bias"
    }
    
    for k, v in state_dict.items():
        if k in mapping:
            new_state_dict[mapping[k]] = v
        elif k.startswith("blocks."):
            # blocks.0.norm1.weight -> encoder.layer.0.norm1.weight
            parts = k.split(".")
            layer_idx = parts[1]
            suffix = ".".join(parts[2:])
            
            hf_prefix = f"encoder.layer.{layer_idx}"
            
            if suffix == "norm1.weight": new_state_dict[f"{hf_prefix}.norm1.weight"] = v
            elif suffix == "norm1.bias": new_state_dict[f"{hf_prefix}.norm1.bias"] = v
            elif suffix == "norm2.weight": new_state_dict[f"{hf_prefix}.norm2.weight"] = v
            elif suffix == "norm2.bias": new_state_dict[f"{hf_prefix}.norm2.bias"] = v
            elif suffix == "ls1.gamma": new_state_dict[f"{hf_prefix}.layer_scale1.lambda1"] = v
            elif suffix == "ls2.gamma": new_state_dict[f"{hf_prefix}.layer_scale2.lambda1"] = v
            elif suffix == "mlp.w1.weight":
                # HF Dinov2SwiGLUFFN expects weights_in to be cat(w1, w2)
                # We'll handle this when we see w2
                pass
            elif suffix == "mlp.w2.weight":
                w1_w = state_dict[f"blocks.{layer_idx}.mlp.w1.weight"]
                new_state_dict[f"{hf_prefix}.mlp.weights_in.weight"] = torch.cat([w1_w, v], dim=0)
            elif suffix == "mlp.w1.bias":
                pass
            elif suffix == "mlp.w2.bias":
                w1_b = state_dict[f"blocks.{layer_idx}.mlp.w1.bias"]
                new_state_dict[f"{hf_prefix}.mlp.weights_in.bias"] = torch.cat([w1_b, v], dim=0)
            elif suffix == "mlp.w3.weight":
                new_state_dict[f"{hf_prefix}.mlp.weights_out.weight"] = v
            elif suffix == "mlp.w3.bias":
                new_state_dict[f"{hf_prefix}.mlp.weights_out.bias"] = v
            elif suffix == "attn.proj.weight": new_state_dict[f"{hf_prefix}.attention.output.dense.weight"] = v
            elif suffix == "attn.proj.bias": new_state_dict[f"{hf_prefix}.attention.output.dense.bias"] = v
            elif suffix == "attn.qkv.weight":
                # Split QKV weight
                dim = v.shape[0] // 3
                new_state_dict[f"{hf_prefix}.attention.attention.query.weight"] = v[:dim]
                new_state_dict[f"{hf_prefix}.attention.attention.key.weight"] = v[dim:2*dim]
                new_state_dict[f"{hf_prefix}.attention.attention.value.weight"] = v[2*dim:]
            elif suffix == "attn.qkv.bias":
                # Split QKV bias
                dim = v.shape[0] // 3
                new_state_dict[f"{hf_prefix}.attention.attention.query.bias"] = v[:dim]
                new_state_dict[f"{hf_prefix}.attention.attention.key.bias"] = v[dim:2*dim]
                new_state_dict[f"{hf_prefix}.attention.attention.value.bias"] = v[2*dim:]
    
    torch.save(new_state_dict, output_path)
    print("转换完成！")

if __name__ == "__main__":
    input_file = "./dinov3-vith/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
    output_file = "./dinov3-vith/pytorch_model.bin"
    convert_meta_to_hf(input_file, output_file)
