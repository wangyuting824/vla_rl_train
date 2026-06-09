import os
import torch
import torch.nn as nn
import numpy as np
import cv2
import gc
import random
import glob
import logging
from PIL import Image
from datetime import datetime
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from transformers import CLIPTokenizer, CLIPTextModel  # 🌟 新增导入 CLIP
from qwen_vl_utils import process_vision_info
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from tqdm.auto import tqdm

# ==========================================
# 1. 配置与日志
# ==========================================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

VLA_MODEL_PATH = "/data/wyt/vla_rl_train/LLaMA-Factory/models/qwen2_vl_sft_merged"
SDXL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
ADAPTER_WEIGHTS = "checkpoints_vla_v5/adapter_v5_ep45.pth"

DISTORTED_DIR = "/data/wyt/vla_rl_train/data/sft_images/"  
ORIGINAL_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/" 
MAIN_DEVICE = "cuda:3" 

# ==========================================
# 2. 模型结构定义
# ==========================================
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(texture_dim, 256, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(256, sd_embed_dim, kernel_size=1),
            nn.LayerNorm([sd_embed_dim, 32, 32])
        )
    def forward(self, z_map):
        return self.proj(z_map).flatten(2).permute(0, 2, 1)

# 🌟 新增：方案 A 的跨模态翻译官
class Text2VisualBridge(nn.Module):
    def __init__(self, text_dim=768, visual_dim=6, spatial_size=32):
        super().__init__()
        self.visual_dim = visual_dim
        self.spatial_size = spatial_size
        
        # 核心映射：将 768 维拉伸为 6 * 32 * 32 = 6144 维
        self.proj = nn.Sequential(
            nn.Linear(text_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, visual_dim * spatial_size * spatial_size)
        )
        
        # 初始化：让它一开始输出接近 0（类似 dummy_z），避免一开始就炸毁画面
        nn.init.normal_(self.proj[2].weight, std=0.01)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, text_embeds):
        x = self.proj(text_embeds)
        # 将扁平的向量重新折叠成 2D 空间特征图 [B, 6, 32, 32]
        return x.view(-1, self.visual_dim, self.spatial_size, self.spatial_size)

def flush_memory():
    gc.collect()
    torch.cuda.empty_cache()

# ==========================================
# 3. 主程序
# ==========================================
def main():
    logger.info("="*60)
    logger.info("启动【方案A：文本-视觉全打通】三图对比流水线")
    logger.info("="*60)

    # --- Step 0: 样本匹配 ---
    distorted_files = glob.glob(os.path.join(DISTORTED_DIR, "*.png"))
    test_img_path = random.choice(distorted_files)
    file_name = os.path.basename(test_img_path)
    logger.info(f"[数据层] 选中样本: {file_name}")

    base_name = file_name.replace(".png", ".npz")
    npz_path = os.path.join(ORIGINAL_DIR, base_name)
    
    img_orig_uint8 = None
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        img_orig_uint8 = data['obs_base'].astype(np.uint8)
        img_orig_uint8 = cv2.resize(img_orig_uint8, (256, 256))
    else:
        img_orig_uint8 = np.zeros((256, 256, 3), dtype=np.uint8)

    # --- Step 1: VLA 决策 ---
    logger.info("[推理层] VLA 大脑正在观察并编写指令 ...")
    vla_model = Qwen2VLForConditionalGeneration.from_pretrained(
        VLA_MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto", 
        max_memory={0: "2GiB", 1: "2GiB", 2: "2GiB", 3: "20GiB"}, trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(VLA_MODEL_PATH)
    
    messages = [{"role": "user", "content": [
        {"type": "image", "image": test_img_path},
        {"type": "text", "text": "Describe texture distortions and provide restoration prompt."}
    ]}]
    
    with torch.inference_mode():
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt").to(vla_model.device)
        generated_ids = vla_model.generate(**inputs, max_new_tokens=80, do_sample=False)
        repair_prompt = processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    logger.info(f"[决策层] VLA 药方: {repair_prompt}")
    del vla_model
    flush_memory()

    # --- Step 2: 跨模态桥接与修复执行 ---
    logger.info("[执行层] 启动 CLIP 与 SDXL 渲染引擎 ...")
    try:
        # 加载 CLIP 模型提取文本向量
        tokenizer = CLIPTokenizer.from_pretrained(SDXL_PATH, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(SDXL_PATH, subfolder="text_encoder", torch_dtype=torch.float16).to(MAIN_DEVICE)
        
        vae = AutoencoderKL.from_pretrained(SDXL_PATH, subfolder="vae", torch_dtype=torch.float16).to(MAIN_DEVICE)
        unet = UNet2DConditionModel.from_pretrained(SDXL_PATH, subfolder="unet", torch_dtype=torch.float16).to(MAIN_DEVICE)
        controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH, torch_dtype=torch.float16).to(MAIN_DEVICE)
        scheduler = DDIMScheduler.from_pretrained(SDXL_PATH, subfolder="scheduler")
        
        # 加载原有适配器和我们新建的桥接器
        adapter = TextureAdapter(texture_dim=6).to(MAIN_DEVICE).eval()
        text_bridge = Text2VisualBridge(text_dim=768, visual_dim=6, spatial_size=32).to(MAIN_DEVICE).half().eval()
        
        if os.path.exists(ADAPTER_WEIGHTS):
            adapter.load_state_dict(torch.load(ADAPTER_WEIGHTS, map_location=MAIN_DEVICE))
            adapter.half()

        raw_img = Image.open(test_img_path).convert("RGB").resize((256, 256))
        img_dist_uint8 = np.array(raw_img)
        img_tensor = torch.from_numpy(img_dist_uint8).float().permute(2, 0, 1).unsqueeze(0).to(MAIN_DEVICE) / 127.5 - 1.0
        
        edge_np = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img_dist_uint8, cv2.COLOR_RGB2GRAY), (3, 3), 0), 50, 150)
        edge_tensor = torch.from_numpy(edge_np).float().unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(MAIN_DEVICE) / 255.0

        with torch.no_grad():
            # 🌟 关键变更：真正将文本转化为了特征 🌟
            text_inputs = tokenizer(
                repair_prompt, padding="max_length", max_length=tokenizer.model_max_length, 
                truncation=True, return_tensors="pt"
            ).to(MAIN_DEVICE)
            
            # 1. 提取文本特征 [1, 768]
            prompt_embeds = text_encoder(text_inputs.input_ids).pooler_output.half()
            
            # 2. 桥接翻译：[1, 768] -> [1, 6, 32, 32]
            predicted_z_map = text_bridge(prompt_embeds)
            
            # 3. 喂给适配器
            context = adapter(predicted_z_map) 

            latents = torch.randn((1, 4, 32, 32), device=MAIN_DEVICE, dtype=torch.float16)
            scheduler.set_timesteps(30)
            
            add_cond = {
                "text_embeds": torch.zeros((1, 1280), device=MAIN_DEVICE, dtype=torch.float16),
                "time_ids": torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=MAIN_DEVICE, dtype=torch.float16)
            }

            for t in tqdm(scheduler.timesteps, desc="纹理去噪推理"):
                down, mid = controlnet(latents, t, encoder_hidden_states=context, 
                                       controlnet_cond=edge_tensor.half(), conditioning_scale=1.2,
                                       added_cond_kwargs=add_cond, return_dict=False)
                noise_pred = unet(latents, t, encoder_hidden_states=context, 
                                  down_block_additional_residuals=down, mid_block_additional_residual=mid,
                                  added_cond_kwargs=add_cond).sample
                latents = scheduler.step(noise_pred, t, latents).prev_sample

            # 安全解码
            vae.to(torch.float32)
            image_fixed_raw = vae.decode(latents.to(torch.float32) / vae.config.scaling_factor).sample
            image_fixed_tensor = (image_fixed_raw[0] / 2 + 0.5).clamp(0, 1)
            image_fixed_uint8 = (image_fixed_tensor.cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            vae.to(torch.float16)

            # 拼接
            triple_combined = np.hstack([img_dist_uint8, image_fixed_uint8, img_orig_uint8])
            save_name = f"triple_bridge_compare_{datetime.now().strftime('%H%M%S')}.png"
            Image.fromarray(triple_combined).save(save_name)
            
            logger.info("="*60)
            logger.info(f"✨ 三图对比生成完毕: {save_name}")

    except Exception as e:
        logger.error(f"失败: {str(e)}")
    finally:
        flush_memory()

if __name__ == "__main__":
    main()