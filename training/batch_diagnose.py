import os
import glob
import torch
import numpy as np
from PIL import Image
import json
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# ==========================================
# 1. 系统配置与路径
# ==========================================
VLA_MODEL_PATH = "/data/wyt/vla_rl_train/LLaMA-Factory/models/qwen2_vl_sft_merged"
DATA_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"

# 保存诊断报告的目录和文件路径
SAVE_DIR = "/data/wyt/vla_rl_train/data/diagnose_data/"
os.makedirs(SAVE_DIR, exist_ok=True)
REPORT_PATH = os.path.join(SAVE_DIR, "dataset_diagnosis_report.json")

DEVICE = "cuda:3"  # 保持使用你跑得通的显卡

# ==========================================
# 2. 主诊断逻辑
# ==========================================
def main():
    print("="*60)
    print(f"🧠 正在加载 Qwen2-VL 诊断大脑...")
    print(f"模型路径: {os.path.basename(VLA_MODEL_PATH)}")
    print("="*60)
    
    # 加载模型和处理器
    vla_model = Qwen2VLForConditionalGeneration.from_pretrained(
        VLA_MODEL_PATH, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        max_memory={3: "20GiB"}, # 匹配你的环境
        trust_remote_code=True
    ).eval()
    
    processor = AutoProcessor.from_pretrained(VLA_MODEL_PATH)
    
    # 扫描数据集
    npz_files = glob.glob(os.path.join(DATA_DIR, "*.npz"))
    if not npz_files:
        print(f"❌ 错误：在 {DATA_DIR} 没有找到任何 .npz 文件！")
        return

    diagnosis_results = []
    print(f"🚀 开始批量看图诊断，共计 {len(npz_files)} 个样本...")

    # 开启推理模式
    with torch.inference_mode():
        for npz_path in tqdm(npz_files, desc="生成诊断报告中"):
            file_name = os.path.basename(npz_path)
            
            # 1. 读取干扰图
            data = np.load(npz_path)
            img_dist_uint8 = data['obs_dist'].astype(np.uint8)
            img_pil = Image.fromarray(img_dist_uint8).convert("RGB")

            # 2. 构造对话
            # 💡 提示词工程：如果你发现生成的词不够丰富，可以把这里的 text 改得更苛刻
            # 例如："Name the objects on the table and write a specific command to restore the table texture."
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img_pil},
                {"type": "text", "text": "Describe texture distortions and provide restoration prompt."}
            ]}]

            # 3. 图像与文本预处理
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(
                text=[text], 
                images=image_inputs, 
                padding=True, 
                return_tensors="pt"
            ).to(DEVICE)
            
            # 4. 生成药方 (Prompt)
            generated_ids = vla_model.generate(**inputs, max_new_tokens=80, do_sample=False)
            generated_ids_trimmed = generated_ids[:, inputs.input_ids.shape[1]:]
            specific_prompt = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]

            # 5. 记录结果
            diagnosis_results.append({
                "npz_path": npz_path,
                "file_name": file_name,
                "specific_prompt": specific_prompt
            })

    # ==========================================
    # 3. 写入 JSON 文件
    # ==========================================
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        json.dump(diagnosis_results, f, ensure_ascii=False, indent=2)

    print("="*60)
    print(f"✅ 批量诊断完美收官！")
    print(f"📄 报告已安全存入: {REPORT_PATH}")
    print("👉 下一步: 运行 prepare_bridge_data_v2.py 把这些句子转化为 .pt 特征！")
    print("="*60)

if __name__ == "__main__":
    main()