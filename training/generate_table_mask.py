import os
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor

# 设置镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def generate_precise_masks():
    DATA_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 加载 DINO (找框)
    dino_id = "IDEA-Research/grounding-dino-tiny"
    dino_processor = AutoProcessor.from_pretrained(dino_id)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device)

    # 2. 加载 SAM (抠图)
    sam_id = "facebook/sam-vit-base" # 也可以用 tiny 版本更轻量
    sam_processor = SamProcessor.from_pretrained(sam_id)
    sam_model = SamModel.from_pretrained(sam_id).to(device)

    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".npz")]
    
    for filename in all_files:
        path = os.path.join(DATA_DIR, filename)
        data = dict(np.load(path, allow_pickle=True))
        
        # 提取受损图
        image_np = data['obs_dist'] # (256, 256, 3)
        image_pil = Image.fromarray(image_np).convert("RGB")

        # --- 第一步：DINO 找桌面矩形框 ---
        inputs = dino_processor(images=image_pil, text="the table.", return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = dino_model(**inputs)
        
        results = dino_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=0.3, text_threshold=0.3, target_sizes=[image_pil.size[::-1]]
        )

        if len(results[0]["boxes"]) > 0:
            # 拿到检测到的第一个 Box
            input_box = results[0]["boxes"][0].cpu().numpy().tolist() # [xmin, ymin, xmax, ymax]

            # --- 第二步：SAM 根据 Box 抠出精确边缘 ---
            sam_inputs = sam_processor(image_pil, input_boxes=[[input_box]], return_tensors="pt").to(device)
            with torch.no_grad():
                sam_outputs = sam_model(**sam_inputs)
            
            # 处理 SAM 输出的掩码
            # SAM 输出通常是 [batch, nb_masks, height, width]
            masks = sam_processor.post_process_masks(
                sam_outputs.pred_masks.cpu(), 
                sam_inputs["original_sizes"].cpu(), 
                sam_inputs["reshaped_input_sizes"].cpu()
            )
            # 取第一个最可信的掩码，转为 uint8
            precise_mask = (masks[0][0][0].numpy() * 255).astype(np.uint8)
        else:
            # 降级方案：没找到就全选
            precise_mask = np.ones((256, 256), dtype=np.uint8) * 255

        # 存回 npz
        data['table_mask'] = precise_mask
        np.savez(path, **data)
        print(f"✅ 精确掩码已生成: {filename}")

if __name__ == "__main__":
    generate_precise_masks()