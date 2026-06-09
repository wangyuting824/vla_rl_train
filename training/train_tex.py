import os
import shutil  # 🌟 新增：用於清理文件夾
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import random
from torch.utils.data import Dataset, DataLoader
from diffusers import ControlNetModel, UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from tqdm.auto import tqdm

# --- 1. 組件導入 ---
# 確保你的目錄下有 appearance_encoder.py 文件
from appearance_encoder import AppearanceEncoder

# --- 2. 紋理適配層 (借鑒 PPT：高維投影 + LayerNorm) ---
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(texture_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, sd_embed_dim),
            nn.LayerNorm(sd_embed_dim) 
        )
        # 初始化為零，讓模型從原始 SDXL 狀態平滑開始
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, z_tex):
        # 輸出形狀: (Batch, 1, 2048)
        return self.proj(z_tex).unsqueeze(1)

# --- 3. 對比損失函數 (借鑒 纹理.py：解決模糊問題) ---
def info_nce_loss(z_anchor, z_positive, temperature=0.07):
    """
    透過拉近生成特徵與真實特徵的距離，強制模型生成清晰紋理
    """
    z_anchor = F.normalize(z_anchor, dim=-1)
    z_positive = F.normalize(z_positive, dim=-1)
    
    # 計算 batch 內的相似度
    logits = torch.matmul(z_anchor, z_positive.T) / temperature
    labels = torch.arange(z_anchor.shape[0]).to(z_anchor.device)
    return F.cross_entropy(logits, labels)

# --- 4. 數據加載器 ---
class TextureDataset(Dataset):
    def __init__(self, npz_dir, augment=True):
        # 過濾掉沒配對成功的殘留文件
        self.files = [os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')]
        self.augment = augment
        
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx], allow_pickle=True)
        
        # 🌟 修正 Key 名稱
        dist_np = data['obs_dist']
        orig_np = data['obs_base']
        
        # 🌟 修正顏色空間 (BGR -> RGB)
        dist_np = cv2.cvtColor(dist_np, cv2.COLOR_BGR2RGB)
        orig_np = cv2.cvtColor(orig_np, cv2.COLOR_BGR2RGB)
        
        # 🌟 現場計算 Canny 邊緣 (作為 ControlNet 的 Hint)
        gray_orig = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
        edge_np = cv2.Canny(gray_orig, 100, 200)
        
        # 數據增強 (保持不變)
        if self.augment:
            if random.random() > 0.5:
                dist_np = cv2.flip(dist_np, 1)
                orig_np = cv2.flip(orig_np, 1)
                edge_np = cv2.flip(edge_np, 1)

        # 轉為 Tensor 歸一化
        dist = torch.from_numpy(dist_np.copy()).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np.copy()).float().permute(2, 0, 1) / 127.5 - 1.0
        
        # Canny 處理 (轉為 3 通道以適配 SDXL ControlNet)
        edge = torch.from_numpy(edge_np.copy()).float().unsqueeze(0).repeat(3, 1, 1) / 255.0

        # 計算 Mask (局部差異)
        mask = (torch.abs(dist - orig).mean(dim=0, keepdim=True) > 0.1).float()
        
        return {
            "distorted": dist,
            "original": orig,
            "hint": edge,
            "mask": mask
        }
def extract_patches(img_tensor, p_size=56):
    """
    将 (B, 3, 224, 224) 的图像切成 16 个 (B*16, 3, 56, 56) 的小块
    """
    # 使用 unfold 在高度和宽度方向上切片
    # img_tensor shape: (B, 3, 224, 224)
    patches = img_tensor.unfold(2, p_size, p_size).unfold(3, p_size, p_size)
    # patches shape: (B, 3, 4, 4, 56, 56) -> 4x4 个块
    
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    # 展平 Batch 和 Patch 维度
    return patches.view(-1, 3, p_size, p_size)
# --- 5. 訓練主程序 ---
def main():
    # --- 參數配置 (路徑請根據實際情況修改) ---
    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset" 
    SAVE_DIR = "checkpoints_vla_v3" 
    
    DEVICE = "cuda"
    BATCH_SIZE = 8     # 對比學習建議 BATCH_SIZE >= 2
    EPOCHS = 30
    LR_ENCODER = 5e-6
    LR_ADAPTER = 5e-5
    ACCUMULATION_STEPS = 4 

    # 🌟 新增：清理舊緩存機制
    if os.path.exists(SAVE_DIR):
        print(f"🧹 檢測到舊的 {SAVE_DIR} 文件夾，正在清理緩存...")
        shutil.rmtree(SAVE_DIR)
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"✨ 已創建全新的權重保存目錄：{SAVE_DIR}")

    # 加載模型
    print("⏳ 正在加載 SDXL 核心組件...")
    vae = AutoencoderKL.from_pretrained(MODEL_PATH, subfolder="vae", local_files_only=True).to(DEVICE).eval()
    unet = UNet2DConditionModel.from_pretrained(MODEL_PATH, subfolder="unet", local_files_only=True).to(DEVICE).eval()
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH, local_files_only=True).to(DEVICE).eval()
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_PATH, subfolder="scheduler", local_files_only=True)

    # 凍結權重
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.requires_grad_(False)

    # 初始化自定義層
    encoder = AppearanceEncoder(texture_dim=6).to(DEVICE)
    adapter = TextureAdapter(texture_dim=6).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {'params': encoder.parameters(), 'lr': LR_ENCODER},
        {'params': adapter.parameters(), 'lr': LR_ADAPTER}
    ], weight_decay=1e-2)

    # 常量準備
    null_context = torch.zeros((BATCH_SIZE, 77, 2048), device=DEVICE)
    add_text_embeds = torch.zeros((BATCH_SIZE, 1280), device=DEVICE)
    add_time_ids = torch.tensor([[1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]] * BATCH_SIZE, device=DEVICE)
    added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
    
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    print("🚀 開始訓練...")
    for epoch in range(EPOCHS):
        dataset = TextureDataset(NPZ_DIR)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
        pb = tqdm(dataloader, desc=f"Epoch {epoch}")
        
        optimizer.zero_grad()
        for i, batch in enumerate(pb):
            orig = batch["original"].to(DEVICE)
            dist = batch["distorted"].to(DEVICE)
            edge = batch["hint"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            # 1. 提取目標圖與擾動圖特徵
            latents = vae.encode(orig).latent_dist.sample() * vae.config.scaling_factor
            # 真實圖像特徵用於對比學習標籤
            orig_for_enc = F.interpolate((orig + 1.0) / 2.0, size=(224, 224))
            orig_for_enc = (orig_for_enc - mean) / std
            z_target = encoder(orig_for_enc)

            dist_for_enc = F.interpolate(
                (dist + 1.0) / 2.0, 
                size=(224, 224), 
                mode='bilinear', 
                align_corners=False
            )
            dist_for_enc = (dist_for_enc - mean) / std
            z_tex = encoder(dist_for_enc)
            tex_embed = adapter(z_tex)
            context = torch.cat([null_context[:, :76, :], tex_embed], dim=1)

            # 2. Diffusion 加噪過程
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (BATCH_SIZE,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 3. 前向推理
            down_block_res, mid_block_res = controlnet(
                noisy_latents, timesteps, encoder_hidden_states=context,
                controlnet_cond=edge, added_cond_kwargs=added_cond_kwargs, return_dict=False,
            )
            model_pred = unet(
                noisy_latents, timesteps, encoder_hidden_states=context,
                down_block_additional_residuals=down_block_res,
                mid_block_additional_residual=mid_block_res,
                added_cond_kwargs=added_cond_kwargs,
            ).sample

            # 4. 🌟 核心損失計算
            mask_lat = F.interpolate(mask, size=model_pred.shape[-2:], mode="nearest")
            loss_noise_all = F.mse_loss(model_pred.float(), noise.float(), reduction="none")
            loss_noise = (loss_noise_all * mask_lat).mean()

            alphas_cumprod = noise_scheduler.alphas_cumprod.to(DEVICE)
            sqrt_alpha_prod = (alphas_cumprod[timesteps] ** 0.5).view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_prod = ((1 - alphas_cumprod[timesteps]) ** 0.5).view(-1, 1, 1, 1)
            pred_x0 = (noisy_latents - sqrt_one_minus_alpha_prod * model_pred) / sqrt_alpha_prod

            loss_reconstruct = (F.mse_loss(pred_x0, latents, reduction="none") * mask_lat).mean()

            decoded = vae.decode(pred_x0 / vae.config.scaling_factor).sample
            decoded_for_enc = F.interpolate((decoded + 1.0) / 2.0, size=(224, 224), mode="bilinear")
            decoded_for_enc = (decoded_for_enc - mean) / std
            z_pred = encoder(decoded_for_enc)
            loss_contrastive = info_nce_loss(z_pred, z_target)

            loss = 0.1 * loss_noise + 20.0 * loss_reconstruct + 2.0 * loss_contrastive
            
            loss = loss / ACCUMULATION_STEPS
            loss.backward()

            if i % 5 == 0:
                pb.set_postfix({
                    "m_noise": f"{loss_noise.item():.4f}", 
                    "recon": f"{loss_reconstruct.item():.4f}",
                    "ctrst": f"{loss_contrastive.item():.4f}"
                })

        torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder_ep{epoch}.pth")
        torch.save(adapter.state_dict(), f"{SAVE_DIR}/adapter_ep{epoch}.pth")
        torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder_latest.pth")
        torch.save(adapter.state_dict(), f"{SAVE_DIR}/adapter_latest.pth")

if __name__ == "__main__":
    main() 