import os
import torch
import numpy as np
import cv2
from PIL import Image
import glob
import random
import torch.nn as nn
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, CLIPTokenizer, CLIPTextModel
from qwen_vl_utils import process_vision_info

# 导入你完美的生成器 API
from restoration_api import RestorationAPI

# ==========================================
# 1. 定义翻译官 Bridge
# ==========================================
class Text2VisualBridge(nn.Module):
    def __init__(self, text_dim=768, visual_dim=6, spatial_size=32):
        super().__init__()
        self.visual_dim = visual_dim
        self.spatial_size = spatial_size
        self.proj = nn.Sequential(
            nn.Linear(text_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, visual_dim * spatial_size * spatial_size)
        )
    def forward(self, text_embeds):
        x = self.proj(text_embeds)
        return x.view(-1, self.visual_dim, self.spatial_size, self.spatial_size)

# ==========================================
# 2. 全链路测试主程序
# ==========================================
def main():
    DEVICE = "cuda:3" # 修复 API 跑在这个卡
    VLA_DEVICE = "auto" # 大脑自动分配
    
    # 路径配置
    VLA_MODEL_PATH = "/data/wyt/vla_rl_train/LLaMA-Factory/models/qwen2_vl_sft_merged"
    BRIDGE_WEIGHTS = "checkpoints_vla_v5/text_bridge_final.pth"
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"

    print("="*60)
    print("🚀 启动 [无原图作弊] 端到端全链路测试...")
    print("链路：干扰图 -> Qwen2-VL -> CLIP -> Bridge -> API -> 修复图")
    print("="*60)

    # --- Step 1: 加载所有组件 ---
    print("🧠 1. 正在加载 Qwen2-VL 大脑...")
    vla_model = Qwen2VLForConditionalGeneration.from_pretrained(
        VLA_MODEL_PATH, torch_dtype=torch.bfloat16, device_map=VLA_DEVICE, trust_remote_code=True
    ).eval()
    processor = AutoProcessor.from_pretrained(VLA_MODEL_PATH)

    print("🗣️ 2. 正在加载 CLIP 语言中枢...")
    tokenizer = CLIPTokenizer.from_pretrained("/data/wyt-stream/stable-diffusion-xl-base-1.0", subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained("/data/wyt-stream/stable-diffusion-xl-base-1.0", subfolder="text_encoder").to(DEVICE).eval()

    print("🌉 3. 正在加载满级翻译官 Bridge...")
    bridge = Text2VisualBridge().to(DEVICE).eval()
    bridge.load_state_dict(torch.load(BRIDGE_WEIGHTS, map_location=DEVICE))

    print("🛠️ 4. 正在加载神级手术刀 Restoration API...")
    api = RestorationAPI(device=DEVICE)

    # --- Step 2: 抽取测试数据 ---
    npz_files = glob.glob(os.path.join(NPZ_DIR, "*.npz"))
    npz_path = random.choice(npz_files)
    data = np.load(npz_path)
    
    img_dist_np = data['obs_dist'].astype(np.uint8)
    img_orig_np = data['obs_base'].astype(np.uint8)
    mask_np = data['table_mask'].astype(np.uint8)
    
    img_pil = Image.fromarray(img_dist_np).convert("RGB")
    print(f"\n🎯 选中测试样本: {os.path.basename(npz_path)}")

    # --- Step 3: 开始全链路正向推演 ---
    with torch.no_grad():
        # [环节 A] 大脑看病，开出药方
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img_pil},
            {"type": "text", "text": "Describe texture distortions and provide restoration prompt."}
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt").to(vla_model.device)
        
        generated_ids = vla_model.generate(**inputs, max_new_tokens=80, do_sample=False)
        prompt = processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        print(f"\n📜 Qwen2-VL 药方: {prompt}")

        # [环节 B] 语言中枢提取文本特征
        text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").to(DEVICE)
        text_embed = text_encoder(text_inputs.input_ids).pooler_output.float() # [1, 768]
        
        # [环节 C] 翻译官将其转化为物理控制特征 z_map
        z_map = bridge(text_embed) # [1, 6, 32, 32]
        print(f"🌉 翻译完毕！z_map 形状: {z_map.shape}, 方差健康度: {z_map.std().item():.4f}")

        # [环节 D] 呼叫 API 进行修复 (一句话的事！)
        print("🛠️ 正在执行像素级修复...")
        restored_img_np = api(z_map=z_map, img_dist_np=img_dist_np, mask_np=mask_np)

    # --- Step 4: 保存结果 ---
    dist_resized = cv2.resize(img_dist_np, (256, 256))
    orig_resized = cv2.resize(img_orig_np, (256, 256))
    triple_combined = np.hstack([dist_resized, restored_img_np, orig_resized])
    
    save_name = "full_pipeline_test.png"
    Image.fromarray(triple_combined).save(save_name)
    
    print("="*60)
    print(f"🎉 全链路跑通！结果已保存至: {save_name}")
    print("如果中间的图成功修复了，这就意味着：你的机器狗彻底掌握了从视觉到语言再到物理操作的魔法！")
    print("="*60)

if __name__ == "__main__":
    main()