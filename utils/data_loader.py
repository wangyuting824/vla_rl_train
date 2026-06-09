import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class RewardDataset(Dataset):
    def __init__(self, json_path):
        # 读取我们刚刚用智谱生成的那个 raw_data.json
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 1. 根据 json 里的路径，去硬盘上加载 npz 文件
        data = np.load(item["image_path"])
        
        # 2. 把那张“受损的脏桌子”提取出来 (因为裁判需要看着脏桌子来打分)
        dist_np = data['obs_dist']
        
        # 3. 把 numpy 矩阵转换成标准的图片格式 (PIL Image)，供大模型提取特征
        image = Image.fromarray(dist_np.astype('uint8')).convert("RGB")
        
        return {
            "images": image,
            "chosen": item["chosen"],
            "rejected": item["rejected"]
        }

def collate_fn(batch):
    """
    这是一个非常关键的打包函数！
    因为我们的输入有图片、有长短不一的字符串，不能像普通数字一样直接叠加。
    这个函数会把它们优雅地整理成一个个列表，发给模型。
    """
    return {
        "images": [item["images"] for item in batch],
        "chosen": [item["chosen"] for item in batch],
        "rejected": [item["rejected"] for item in batch]
    }