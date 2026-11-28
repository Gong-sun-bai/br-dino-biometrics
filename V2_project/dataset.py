import os
import torch
import mxnet as mx
import numpy as np
import random
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from collections import defaultdict
from tqdm import tqdm  # 修复 NameError: name 'tqdm' is not defined

class CasiaWebFaceDataset(Dataset):
    def __init__(self, root_dir, num_identities=100, images_per_identity=20, transform=None):
        self.root_dir = root_dir
        self.path_imgrec = os.path.join(root_dir, 'train.rec')
        self.path_imgidx = os.path.join(root_dir, 'train.idx')
        self.transform = transform
        
        print(f"正在构建子集：目标 {num_identities} 人，每人 {images_per_identity} 张图...")
        record = mx.recordio.MXIndexedRecordIO(self.path_imgidx, self.path_imgrec, 'r')
        
        # 1. 建立 ID 到 Keys 的索引表
        id_to_keys = defaultdict(list)
        all_keys = list(record.keys)
        if 0 in all_keys: all_keys.remove(0)
        
        print("开始扫描索引并解析标签...")
        for k in tqdm(all_keys, desc="Scanning Index"):
            s = record.read_idx(k)
            if s is None: continue
            
            header, _ = mx.recordio.unpack(s)
            
            # 解决 TypeError: only size-1 arrays can be converted to Python scalars
            label_raw = header.label
            if isinstance(label_raw, np.ndarray):
                curr_id = int(label_raw[0])
            else:
                curr_id = int(label_raw)
            
            id_to_keys[curr_id].append(k)

        # 2. 选取 ID：优先选取图片充足的人
        # 按图片数量从大到小排序
        sorted_ids = sorted(id_to_keys.keys(), key=lambda x: len(id_to_keys[x]), reverse=True)
        
        # 如果实际人数少于要求的人数，则取全部
        actual_num_identities = min(num_identities, len(sorted_ids))
        selected_ids = sorted_ids[:actual_num_identities]
        
        self.valid_keys = []
        self.mapped_labels = []
        
        # 3. 采样逻辑：如果图片不够，进行有放回抽样凑齐（Over-sampling）
        random.seed(42)
        for mapped_id, original_id in enumerate(selected_ids):
            keys = id_to_keys[original_id]
            
            if len(keys) >= images_per_identity:
                # 图片充足，随机选不重复的
                sampled_keys = random.sample(keys, images_per_identity)
            else:
                # 图片不足，允许重复抽样凑齐，确保每个 ID 权重一致
                sampled_keys = random.choices(keys, k=images_per_identity)
                
            self.valid_keys.extend(sampled_keys)
            self.mapped_labels.extend([mapped_id] * images_per_identity)
            
        self.num_classes = len(selected_ids)
        self.imgrec = None # 延迟加载，防止多线程错误
        
        print(f"构建完成！最终分类人数: {self.num_classes}，总样本数: {len(self.valid_keys)}")

    def __len__(self):
        # 现在 self.valid_keys 已在 __init__ 中定义
        return len(self.valid_keys)

    def __getitem__(self, idx):
        if self.imgrec is None:
            self.imgrec = mx.recordio.MXIndexedRecordIO(self.path_imgidx, self.path_imgrec, 'r')
        
        try:
            s = self.imgrec.read_idx(self.valid_keys[idx])
            _, img_data = mx.recordio.unpack(s)
            img_np = mx.image.imdecode(img_data).asnumpy()
            img_pil = Image.fromarray(img_np)
            
            # 确保应用 transform
            if self.transform:
                img_tensor = self.transform(img_pil)
            else:
                # 默认保底处理
                img_tensor = transforms.ToTensor()(img_pil)
                
            label = self.mapped_labels[idx]
            return img_tensor, label
        except Exception as e:
            # 打印错误方便调试，生产环境可关闭
            # print(f"Error loading idx {idx}: {e}")
            return torch.zeros((3, 224, 224)), 0