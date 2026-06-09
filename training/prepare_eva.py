import numpy as np
import os
import random
import json
from PIL import Image

data_dir = "/data/wyt/vla_rl_train/libero_texture_dataset"
output_image_dir = "/data/wyt/vla_rl_train/data/eval_images"
os.makedirs(output_image_dir, exist_ok=True)

# 1. 随机找 20 个 npz 文件
all_npz = [f for f in os.listdir(data_dir) if f.endswith('.npz')]
sampled_npz = random.sample(all_npz, 20)

eval_data = []

for idx, f in enumerate(sampled_npz):
    data = np.load(os.path.join(data_dir, f))
    # 假设你的 npz 里，'distorted_img' 是扰动后的图，或者是某个特定的 key
    # 如果不知道 key 是什么，可以先 print(data.files) 看看
    img_array = data['image'] # 这里根据你 npz 真实的 key 修改
    
    # 保存为临时 png 供模型读取
    img_path = os.path.join(output_image_dir, f"test_{idx}.png")
    Image.fromarray(img_array).save(img_path)
    
    # 构造 Alpaca 格式的条目
    eval_data.append({
        "instruction": "<image>\nYou are an expert in robotic visual repair. Please observe this distorted table and write a detailed English prompt to guide an AI to restore it.",
        "input": "",
        "images": [img_path]
    })

# 2. 保存为验证集
with open("/data/wyt/vla_rl_train/data/eval_set.json", "w") as f:
    json.dump(eval_data, f, indent=2)