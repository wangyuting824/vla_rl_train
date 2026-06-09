import torch
import json
import os
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from pathlib import Path
from tqdm import tqdm

# ================= 1. 配置区 =================
TRIPLET_ROOT = Path("/data/wyt/vla_rl_train/data/rl_triplet_dataset")
MODEL_PATH = "/data/wyt/models/blip2-opt-2.7b"

def get_latest_run_dir(root_path):
    subdirs = [d for d in root_path.iterdir() if d.is_dir() and d.name.startswith("viewpoint_alignment_")]
    return max(subdirs, key=lambda d: d.name) if subdirs else None

LATEST_DIR = get_latest_run_dir(TRIPLET_ROOT)
INPUT_JSON_PATH = LATEST_DIR / "train_viewpoint_triplet.json" if LATEST_DIR else None
OUTPUT_JSON_PATH = LATEST_DIR / "train_viewpoint_with_captions.json" if LATEST_DIR else None

FIXED_PREFIX = "Professional robotics perspective,"
FIXED_SUFFIX = "industrial laboratory, high-end simulation style."

# =========================================

def get_clean_attribute(processor, model, device, image, question, options=None):
    prompt = f"Question: {question} Answer:"
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device, torch.float16)
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=15, num_beams=5, do_sample=False)
    
    res = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip().lower()
    if options:
        for opt in options:
            if opt in res: return opt
        return options[0]
    return res

def run_integrated_captioning():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not INPUT_JSON_PATH or not INPUT_JSON_PATH.exists():
        print(f"❌ 找不到输入 JSON: {INPUT_JSON_PATH}")
        return

    print(f"⏳ 加载 BLIP-2 模型...")
    processor = Blip2Processor.from_pretrained(MODEL_PATH)
    model = Blip2ForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype=torch.float16).to(device)

    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        triplet_data = json.load(f)

    final_dataset = []
    for item in tqdm(triplet_data, desc="生成视角描述"):
        sid = item.get("sample_id")
        img_path = item.get("state_image") # 直接从 JSON 读取
        
        if not img_path or not os.path.exists(img_path):
            continue

        try:
            raw_image = Image.open(img_path).convert("RGB")
            
            # 1. 识别视角状态 (关键！)
            view_status = get_clean_attribute(
                processor, model, device, raw_image, 
                "Is the camera view tilted, skewed, or straight?",
                options=["tilted", "skewed", "straight"]
            )

            # 2. 识别物体
            obj_type = get_clean_attribute(
                processor, model, device, raw_image, 
                "What is the main object? bowl, plate, tray, or can?",
                options=["bowl", "plate", "tray", "can"]
            )

            # 3. 语法拼装
            image_caption = (
                f"{FIXED_PREFIX} showing a {view_status} camera view of a {obj_type} "
                f"on the workspace, {FIXED_SUFFIX}"
            )
            
            new_record = item.copy()
            new_record["image_caption"] = image_caption
            final_dataset.append(new_record)
            
        except Exception as e:
            print(f"⚠️ 出错 {sid}: {e}")

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f_out:
        json.dump(final_dataset, f_out, indent=4, ensure_ascii=False)

    print(f"\n✨ 生成成功！结果: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    run_integrated_captioning()