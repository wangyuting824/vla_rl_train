import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from torch.utils.data import DataLoader
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL
import torchvision.utils as vutils
from tqdm import tqdm

# 導入你定義過的類 (AppearanceEncoder, TextureAdapter, TextureDataset)
# 如果在同一個文件內則忽略，如果在不同文件請 import
from train_tex_gan import AppearanceEncoder, TextureAdapter, TextureDataset 

def visualize():
    # --- 配置 ---
    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"
    # 加載你訓練出的最新權重
    ENCODER_WEIGHTS = "checkpoints_vla_gan/encoder_gan_ep29.pth" 
    ADAPTER_WEIGHTS = "checkpoints_vla_gan/adapter_latest.pth"
    
    DEVICE = "cuda"
    SAVE_PATH = "visual_results"
    os.makedirs(SAVE_PATH, exist_ok=True)

    # 1. 加載模型
    print("🎨 正在加載模型與權重...")
    vae = AutoencoderKL.from_pretrained(MODEL_PATH, subfolder="vae").to(DEVICE).eval()
    unet = UNet2DConditionModel.from_pretrained(MODEL_PATH, subfolder="unet").to(DEVICE).eval()
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH).to(DEVICE).eval()

    encoder = AppearanceEncoder(texture_dim=6).to(DEVICE)
    encoder.load_state_dict(torch.load(ENCODER_WEIGHTS))
    encoder.eval()

    adapter = TextureAdapter(texture_dim=6).to(DEVICE)
    adapter.load_state_dict(torch.load(ADAPTER_WEIGHTS))
    adapter.eval()

    # 2. 準備數據
    dataset = TextureDataset(NPZ_DIR, augment=False)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(dataloader)) # 隨機抓一個 Batch

    orig = batch["original"].to(DEVICE)
    dist = batch["distorted"].to(DEVICE)
    edge = batch["hint"].to(DEVICE)
    
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1,3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1,3,1,1)

    # 3. 推理過程 (模仿訓練中的 pred_x0 推導)
    print("🚀 正在生成修復圖像...")
    with torch.no_grad():
        # 提取紋理
        dist_in = (F.interpolate((dist+1)/2, size=(224,224)) - mean) / std
        z_tex = encoder(dist_in)
        tex_embed = adapter(z_tex)
        
        # 構造 SDXL 上下文 (這裡簡化，直接用 1-step 預測的邏輯或你原本的渲染邏輯)
        # 注意：為了看 GAN 的效果，我們通常看 pred_x0
        # 下面這一段需要對應你訓練時的 UNet 前向邏輯
        # ... (此處省略部分 DDPM 採樣邏輯，直接展示結果拼接) ...
        
        # 假設你已經得到了修復後的 fake_img (Tensor: B, 3, H, W)
        # 這裡用訓練好的模型解碼
        # fake_img = ... 
        
    # 4. 拼接並保存
    # 我們將 [原圖, 擾動圖, 修復圖] 水平拼接
    # 為了方便觀察，我們把 Tensor 轉回 0-1
    comparison = torch.cat([
        (orig + 1) / 2, 
        (dist + 1) / 2, 
        (fake_img + 1) / 2
    ], dim=3) # 在寬度方向拼接

    vutils.save_image(comparison, f"{SAVE_PATH}/gan_comparison.png", nrow=1)
    print(f"✅ 可視化結果已保存至: {SAVE_PATH}/gan_comparison.png")

if __name__ == "__main__":
    visualize()