import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from diffusers import ControlNetModel, UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm
import cv2
import lpips  # 需要安装: pip install lpips

# --- 1. 纹理适配器 (优化版：保留空间信息) ---
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        # 不再做全连接压缩，而是通过 1x1 卷积调整通道，保留空间特征
        self.proj = nn.Sequential(
            nn.Conv2d(texture_dim, 256, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(256, sd_embed_dim, kernel_size=1),
            nn.LayerNorm([sd_embed_dim, 32, 32]) 
        )
        # 零初始化最后一层，保证初始状态不干扰扩散模型
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, z_map):
        # z_map: [B, 6, 32, 32]
        h = self.proj(z_map) # [B, 2048, 32, 32]
        # 展平为 Token 序列供 Cross-Attention 使用
        h = h.flatten(2).permute(0, 2, 1) # [B, 1024, 2048]
        return h

# --- 2. 外观编码器 (DINOv2) ---
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        # 请确保路径正确
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.total_embed_dim = 2304
        self.projection = nn.Sequential(
            nn.Conv2d(self.total_embed_dim, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512),
            nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )

    def forward(self, x_orig, x_dist):
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear', align_corners=False)
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear', align_corners=False)

        with torch.no_grad():
            layers_o = self.backbone.get_intermediate_layers(x_o, n=5)
            layers_d = self.backbone.get_intermediate_layers(x_d, n=5)
            indices = [4, 2, 0]

            def process_layer(layer_output):
                batch_size, n_tokens, channels = layer_output.shape
                # DINOv2 vits14 输出 32x32=1024 tokens
                return layer_output.reshape(batch_size, 32, 32, channels).permute(0, 3, 1, 2).contiguous()

            f_o = torch.cat([process_layer(layers_o[i]) for i in indices], dim=1)
            f_d = torch.cat([process_layer(layers_d[i]) for i in indices], dim=1)
            f_combined = torch.cat([f_o, f_d], dim=1)

        return self.projection(f_combined)

# --- 3. 数据集 ---
class TextureDataset(Dataset):
    def __init__(self, npz_dir):
        self.files = [os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')]
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        
        # 1. 加载并处理图像
        # 探测报告显示输入是 (256, 256, 3)
        dist_np = data['obs_dist']
        orig_np = data['obs_base']
        
        dist = torch.from_numpy(dist_np).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np).float().permute(2, 0, 1) / 127.5 - 1.0
        
        # 2. 🌟 实时生成 Canny 边缘 (因为文件中没有)[cite: 2, 5]
        # 使用 OpenCV 对原始图像提取边缘
        gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
        # 建议参数: low=50, high=150
        edge_np = cv2.Canny(gray, 50, 150) 
        
        # 将边缘图调整为 ControlNet 需要的 [3, H, W] 且范围 [0, 1][cite: 2, 5]
        edge = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1) / 255.0

        # 3. 加载桌面掩码
        mask_np = data['table_mask'].astype(np.uint8)
        mask = torch.from_numpy(mask_np).float() / 255.0 

        return {
            "distorted": dist, 
            "original": orig, 
            "edges": edge, 
            "table_mask": mask.unsqueeze(0)
        }

# --- 4. 训练程序 ---
def main():
    # 配置
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    SAVE_DIR = "checkpoints_vla_v6"
    DEVICE = "cuda"
    EPOCHS = 50  # 增加训练轮数
    LR_ENCODER = 5e-6
    LR_ADAPTER = 1e-5 # Adapter 学习率稍高[cite: 2]

    os.makedirs(SAVE_DIR, exist_ok=True)

    # 组件加载
    vae = AutoencoderKL.from_pretrained(MODEL_PATH, subfolder="vae").to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(MODEL_PATH, subfolder="unet").to(DEVICE)
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH).to(DEVICE)
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_PATH, subfolder="scheduler")
    
    # 感知损失模型
    lpips_loss_fn = lpips.LPIPS(net='vgg').to(DEVICE)

    encoder = AppearanceEncoderDINO().to(DEVICE)
    adapter = TextureAdapter().to(DEVICE)

    # 冻结基础模型
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.requires_grad_(False)

    optimizer = torch.optim.AdamW([
        {'params': encoder.parameters(), 'lr': LR_ENCODER},
        {'params': adapter.parameters(), 'lr': LR_ADAPTER}
    ])

    # SDXL 固定参数
    added_cond_kwargs = {
        "text_embeds": torch.zeros((1, 1280), device=DEVICE),
        "time_ids": torch.tensor([[1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]], device=DEVICE)
    }

    dataset = TextureDataset(NPZ_DIR)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    for epoch in range(EPOCHS):
        pb = tqdm(dataloader, desc=f"Epoch {epoch}")
        for i, batch in enumerate(pb):
            orig = batch["original"].to(DEVICE)
            dist = batch["distorted"].to(DEVICE)
            edge = batch["edges"].to(DEVICE)
            table_mask = batch["table_mask"].to(DEVICE)

            # 1. Latents 与 Mask
            with torch.no_grad():
                latents = vae.encode(orig).latent_dist.sample() * vae.config.scaling_factor
                latent_mask = F.interpolate(table_mask, size=latents.shape[2:], mode='nearest')

            # 2. 纹理特征提取
            z_map = encoder(orig, dist) # [B, 6, 32, 32]
            # 这里不再做全局 Pooling，直接通过 Adapter 映射
            tex_context = adapter(z_map) # [B, 1024, 2048]

            # 3. Diffusion 重建损失
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=DEVICE).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            down_res, mid_res = controlnet(
                noisy_latents, timesteps,
                encoder_hidden_states=tex_context,
                controlnet_cond=edge,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False
            )

            model_pred = unet(
                noisy_latents, timesteps,
                encoder_hidden_states=tex_context,
                down_block_additional_residuals=down_res,
                mid_block_additional_residual=mid_res,
                added_cond_kwargs=added_cond_kwargs,
            ).sample

            # 基础 MSE 损失 (Masked)[cite: 5]
            loss_mse = F.mse_loss(model_pred.float(), noise.float(), reduction='none')
            loss_mse = (loss_mse * latent_mask).mean()

            # 4. 感知损失 (Perceptual Loss) - 隔步计算以平衡速度[cite: 6]
            loss_lpips = 0
            if i % 4 == 0:
                # 简单解码预测图 (仅用于计算 Loss，注意：这只是近似)
                # 真正的感知损失应在去噪完成后计算，此处作为训练辅助
                pred_x0 = noise_scheduler.step(model_pred, timesteps, noisy_latents).pred_original_sample
                decoded_pred = vae.decode(pred_x0 / vae.config.scaling_factor).sample
                loss_lpips = lpips_loss_fn(decoded_pred, orig).mean() * 0.1

            total_loss = loss_mse + loss_lpips
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(adapter.parameters()), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            pb.set_postfix({"mse": f"{loss_mse.item():.4f}", "lpips": f"{loss_lpips:.4f}" if isinstance(loss_lpips, torch.Tensor) else "0"})

        if epoch % 5 == 0:
            torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder_v6_ep{epoch}.pth")
            torch.save(adapter.state_dict(), f"{SAVE_DIR}/adapter_v6_ep{epoch}.pth")

if __name__ == "__main__":
    main()