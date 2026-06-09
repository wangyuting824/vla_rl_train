import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from tqdm.auto import tqdm

# 注意：请确保这些类定义与你最新的 train_tex_lora.py 一致
from train_tex_lora import AppearanceEncoderDINO, TextureDataset

# ==================== 1. 纹理适配器 (与训练完全保持一致，未改动) ====================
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
        h = self.proj(z_map)
        h = h.flatten(2).permute(0, 2, 1) 
        return h

# ==================== 2. 重写 Dataset 的 Canny 提取 (加入模糊抗变形) ====================
class InferenceTextureDataset(TextureDataset):
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        
        dist_np = data['obs_dist']
        orig_np = data['obs_base']
        
        dist = torch.from_numpy(dist_np).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np).float().permute(2, 0, 1) / 127.5 - 1.0
        
        # 【修改1：优化 Canny 提取，加入高斯模糊净化边缘，让物体框架更稳固】
        gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)  # 消除噪点干扰
        edge_np = cv2.Canny(blurred, 50, 150) 
        
        edge = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1) / 255.0

        mask_np = data['table_mask'].astype(np.uint8)
        mask = torch.from_numpy(mask_np).float() / 255.0 

        return {"distorted": dist, "original": orig, "edges": edge, "table_mask": mask.unsqueeze(0)}

def main():
    # --- 1. 配置参数 ---
    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    
    SAVE_DIR = "checkpoints_vla_v5"
    ENCODER_WEIGHTS = f"{SAVE_DIR}/encoder_v5_ep45.pth"
    ADAPTER_WEIGHTS = f"{SAVE_DIR}/adapter_v5_ep45.pth" 

    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    DEVICE = "cuda"
    RESULT_NAME = "visual_v5_fixed_objects.png"

    print(f"🎨 正在加载模型权重...")

    # --- 2. 加载模型组件 ---
    vae = AutoencoderKL.from_pretrained(MODEL_PATH, subfolder="vae").to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(MODEL_PATH, subfolder="unet").to(DEVICE)
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH).to(DEVICE)
    scheduler = DDIMScheduler.from_pretrained(MODEL_PATH, subfolder="scheduler")
    
    encoder = AppearanceEncoderDINO(texture_dim=6).to(DEVICE).eval()
    if os.path.exists(ENCODER_WEIGHTS):
        encoder.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location=DEVICE))

    adapter = TextureAdapter(texture_dim=6).to(DEVICE).eval()
    if os.path.exists(ADAPTER_WEIGHTS):
        adapter.load_state_dict(torch.load(ADAPTER_WEIGHTS, map_location=DEVICE))
    else:
        print(f"❌ 警告：未找到权重 {ADAPTER_WEIGHTS}")
        return

    # --- 3. 获取测试数据 ---
    dataset = InferenceTextureDataset(NPZ_DIR) # 使用继承后优化了Canny的Dataset
    idx = np.random.randint(len(dataset))
    batch = dataset[idx]
    
    img_o = batch["original"].unsqueeze(0).to(DEVICE) 
    img_d = batch["distorted"].unsqueeze(0).to(DEVICE) 
    edge = batch["edges"].unsqueeze(0).to(DEVICE) 

    # --- 4. 提取特征并推理 ---
    with torch.no_grad():
        z_map = encoder(img_o, img_d)
        context = adapter(z_map) 
        
        add_cond = {
            "text_embeds": torch.zeros((1, 1280), device=DEVICE),
            "time_ids": torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=DEVICE, dtype=torch.float32)
        }

        latents = torch.randn((1, 4, 32, 32), device=DEVICE)
        scheduler.set_timesteps(30)

        for t in tqdm(scheduler.timesteps, desc="正在进行纹理修复推理"):
            down, mid = controlnet(
                latents, t, 
                encoder_hidden_states=context, 
                controlnet_cond=edge, 
                conditioning_scale=1.2,  # 【修改2：增强 ControlNet 对物体轮廓的强制约束，原为默认1.0】
                added_cond_kwargs=add_cond, 
                return_dict=False
            )
            
            noise_pred = unet(
                latents, t, 
                encoder_hidden_states=context, 
                down_block_additional_residuals=down, 
                mid_block_additional_residual=mid, 
                added_cond_kwargs=add_cond
            ).sample
            
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        # 解码像素
        image_fixed = vae.decode(latents / vae.config.scaling_factor).sample
        image_fixed = (image_fixed / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
        image_fixed = (image_fixed * 255).astype(np.uint8)

        # 【修改3：基于掩码的结构保真融合】
        # 强制保护非桌面区域（机械臂、牛奶盒等物体），完美解决任何扭曲和重影
        dist_img_np = ((img_d[0].cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        mask_np = batch["table_mask"][0].cpu().numpy().squeeze() # [256, 256]
        
        # 将 mask 转换为 3 通道，并做轻微模糊过渡，防止拼接边缘过于生硬
        mask_3d = np.stack([mask_np]*3, axis=-1)
        mask_3d = cv2.GaussianBlur(mask_3d, (3, 3), 0)

        # 融合逻辑：桌面区域 (mask=1) 使用生成的图像，非桌面区域 (mask=0) 强制使用原始输入的完好物体
        image_fixed = (image_fixed * mask_3d + dist_img_np * (1.0 - mask_3d)).astype(np.uint8)

    # --- 5. 保存可视化 ---
    def to_vis(t):
        return ((t[0].cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    res_img = cv2.resize(image_fixed, (256, 256))
    combined = np.hstack([to_vis(img_d), res_img, to_vis(img_o)])
    Image.fromarray(combined).save(RESULT_NAME)
    print(f"\n✨ 防变形修复效果图已保存至: {RESULT_NAME}")

if __name__ == "__main__":
    main()