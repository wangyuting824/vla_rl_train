import torch
import json
import os
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from pathlib import Path
from tqdm import tqdm

# ================= 1. 配置区 =================
# 自动定位最新的数据目录
TRIPLET_ROOT = Path("/data/wyt/rl_dataset_capture/rl_triplet_dataset")
PERTURBED_BASE = Path("/data/wyt/rl_dataset_capture/perturbed")
MODEL_PATH = "/data/wyt/models/blip2-opt-2.7b"

def get_latest_run_dir(root_path):
    subdirs = [d for d in root_path.iterdir() if d.is_dir() and d.name.startswith("run_")]
    return max(subdirs, key=lambda d: d.name) if subdirs else None

LATEST_DIR = get_latest_run_dir(TRIPLET_ROOT)
INPUT_JSON_PATH = LATEST_DIR / "train_lighting.json" if LATEST_DIR else None
OUTPUT_JSON_PATH = LATEST_DIR / "train_with_captions.json" if LATEST_DIR else None

# 固定的渲染描述，确保提示词的高级感
FIXED_PREFIX = "Cinematic industrial photography of a silver robotic arm with a metallic parallel gripper,"
FIXED_SUFFIX = "laboratory setting, professional lighting, highly detailed, 8k."

# =========================================

def get_clean_attribute(processor, model, device, image, question, options=None):
    """
    专用属性提取函数：
    1. 强制使用固定的简单问题。
    2. 如果提供了选项，强制从选项中匹配核心词。
    """
    prompt = f"Question: {question} Answer:"
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device, torch.float16)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=15, 
            num_beams=5, 
            do_sample=False
        )
    
    res = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip().lower()
    
    # 清洗：只取 Answer: 之后的部分
    if "answer:" in res: 
        res = res.split("answer:")[-1].strip()
    
    # 强制选项匹配逻辑（如果识别结果包含选项中的词，则返回该词）
    if options:
        for opt in options:
            if opt in res:
                return opt
        return options[0]  # 如果都没匹配上，返回第一个作为保底（如 'box'）
    return res

def find_real_path(sid, stored_path):
    """路径纠错"""
    if stored_path and os.path.exists(stored_path):
        return stored_path
    for batch_dir in PERTURBED_BASE.iterdir():
        if batch_dir.is_dir():
            for ext in [".png", ".jpg", ".jpeg"]:
                p = batch_dir / f"{sid}{ext}"
                if p.exists(): return str(p)
    return None

def run_integrated_captioning():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    if not INPUT_JSON_PATH or not INPUT_JSON_PATH.exists():
        print(f"❌ 找不到输入 JSON: {INPUT_JSON_PATH}")
        return

    print(f"⏳ 正在加载 BLIP-2 模型...")
    processor = Blip2Processor.from_pretrained(MODEL_PATH)
    model = Blip2ForConditionalGeneration.from_pretrained(
        MODEL_PATH, 
        torch_dtype=torch.float16
    ).to(device)

    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        triplet_data = json.load(f)

    final_dataset = []
    print(f"🚀 开始为 {len(triplet_data)} 条样本生成结构化描述...")

    for item in tqdm(triplet_data):
        sid = item.get("sample_id")
        img_path = find_real_path(sid, item.get("original_perturbed_image"))
        
        if not img_path:
            continue

        try:
            raw_image = Image.open(img_path).convert("RGB")
            
            # --- 分步提取属性 ---
            # 1. 识别物体类别（限制在 Libero 常见物料中）
            obj_type = get_clean_attribute(
                processor, model, device, raw_image, 
                "What kind of object is on the table? bowl, plate, tray, or box?",
                options=["bowl", "plate", "tray", "box"]
            )

            # 2. 识别物体颜色
            obj_color = get_clean_attribute(
                processor, model, device, raw_image, 
                f"What is the color of the {obj_type}?", 
                options=["red", "blue", "green", "black", "white", "yellow", "metallic", "silver"]
            )

            # --- 最终语法拼装 ---
            # 这里的桌子颜色直接硬编码为 'brown wooden'，防止模型乱猜
            image_caption = (
                f"{FIXED_PREFIX} interacting with a {obj_color} {obj_type} "
                f"on a brown wooden workbench, {FIXED_SUFFIX}"
            )
            
            new_record = item.copy()
            new_record["image_caption"] = image_caption
            new_record["original_perturbed_image"] = img_path 
            
            final_dataset.append(new_record)
            
        except Exception as e:
            print(f"⚠️ 处理 {sid} 出错: {e}")

    # 保存最终 JSON
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f_out:
        json.dump(final_dataset, f_out, indent=4, ensure_ascii=False)

    print(f"\n✨ 生成成功！共 {len(final_dataset)} 条数据。")
    print(f"📂 结果文件: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    run_integrated_captioning()