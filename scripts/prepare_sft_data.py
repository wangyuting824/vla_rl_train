import os
import json
import numpy as np
from PIL import Image
from tqdm import tqdm

# 配置路径
RAW_JSON_PATH = "data/raw_data.json"           # 智谱跑出来的原始数据
OUTPUT_JSON_PATH = "data/qwen_sft_data.json"   # 将要喂给 Qwen 的训练数据
IMAGE_SAVE_DIR = "data/sft_images"             # 存放转换后的 png 图片的文件夹

def main():
    os.makedirs(IMAGE_SAVE_DIR, exist_ok=True)
    
    with open(RAW_JSON_PATH, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
        
    sft_dataset = []
    
    print(f"🔄 开始转换数据，总计 {len(raw_data)} 条...")
    for i, item in enumerate(tqdm(raw_data)):
        npz_path = item["image_path"]
        chosen_prompt = item["chosen"]
        
        # 1. 提取并保存图像
        file_name = os.path.basename(npz_path).replace(".npz", ".png")
        save_path = os.path.join(IMAGE_SAVE_DIR, file_name)
        
        try:
            data = np.load(npz_path)
            dist_np = data['obs_dist']
            img = Image.fromarray(dist_np.astype('uint8')).convert("RGB")
            img.save(save_path)
        except Exception as e:
            print(f"⚠️ 图片提取失败 {npz_path}: {e}")
            continue

        # 2. 构造 ShareGPT 格式的多模态对话
        # 注意：这里我们让 user 的提示词也保持全英文，给 Qwen 提供最纯净的语境
        system_instruction = "You are an expert in robotic visual repair. Please observe this distorted table and write a detailed English prompt to guide an AI to restore it."
        
        sft_item = {
            "messages": [
                {
                    "role": "user",
                    "content": f"<image>\n{system_instruction}"
                },
                {
                    "role": "assistant",
                    # 这里填入我们千辛万苦跑出来的“满分答案”
                    "content": chosen_prompt 
                }
            ],
            # 记录绝对路径，大模型训练框架才能找到图
            "images": [os.path.abspath(save_path)] 
        }
        
        sft_dataset.append(sft_item)
        
    # 3. 保存训练数据集
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(sft_dataset, f, ensure_ascii=False, indent=2)
        
    print(f"\n✅ SFT 数据集已生成！共 {len(sft_dataset)} 条记录。")
    print(f"📁 训练数据已保存至: {OUTPUT_JSON_PATH}")
    print(f"🖼️ 提取的图片已保存至: {IMAGE_SAVE_DIR}")

if __name__ == "__main__":
    main()