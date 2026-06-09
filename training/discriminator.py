import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import lpips  # 确保已安装: pip install lpips
from torch.utils.data import Dataset, DataLoader
from diffusers import ControlNetModel, UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from tqdm.auto import tqdm
import torchvision.models as models

# ==========================================
# 1. 核心网络组件 (保留最强架构)
# ==========================================
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        # 1x1 卷积，保留 32x32 的空间网格信息
        self.proj = nn.Sequential(
            nn.Conv2d(texture_dim, 256, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(256, sd_embed_dim, kernel_size=1),
            nn.LayerNorm([sd_embed_dim, 32, 32]) 
        )
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, z_map):
        h = self.proj(z_map) 
        h = h.flatten(2).permute(0, 2, 1) # [B, 1024, 2048]
        return h

class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        # 强制本地加载 DINOv2，解决断网报错
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.total_embed_dim = 2304
        self.projection = nn.Sequential(
            nn.Conv2d(self.total_embed_dim, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512), nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1), nn.GELU(),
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
                return layer_output.reshape(batch_size, 32, 32, channels).permute(0, 3, 1, 2).contiguous()

            f_o = torch.cat([process_layer(layers_o[i]) for i in indices], dim=1)
            f_d = torch.cat([process_layer(layers_d[i]) for i in indices], dim=1)
            f_combined = torch.cat([f_o, f_d], dim=1)

        return self.projection(f_combined)

class TextureDiscriminator(nn.Module):
    def __init__(self, in_channels=3, tex_dim=6):
        super().__init__()
        self.tex_proj = nn.Conv2d(tex_dim, 256, kernel_size=1)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2)
        )
        self.final = nn.Conv2d(512, 1, 3, padding=1)

    def forward(self, x, z_tex):
        img_feat = self.conv(x)
        tex_feat = self.tex_proj(z_tex)
        tex_feat = F.interpolate(tex_feat, size=img_feat.shape[2:], mode='bilinear')
        return self.final(torch.cat([img_feat, tex_feat], dim=1))

# ==========================================
# 2. 优化边缘提取的数据集
# ==========================================
class TextureDataset(Dataset):
    def __init__(self, npz_dir):
        self.files = [os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')]
    def __len__(self): return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        dist_np = data['obs_dist']
        orig_np = data['obs_base']
        
        # 图像归一化到 [-1, 1]
        dist = torch.from_numpy(dist_np).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np).float().permute(2, 0, 1) / 127.5 - 1.0
        
        # 稳定版 Canny 提取（加入适度高斯模糊抗造）
        gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edge_np = cv2.Canny(blurred, 50, 150) 
        edge = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1) / 255.0
        
        # 严格桌面掩码
        mask_np = data['table_mask'].astype(np.uint8)
        mask = torch.from_numpy(mask_np).float() / 255.0 

        return {"distorted": dist, "original": orig, "edges": edge, "table_mask": mask.unsqueeze(0)}

# ==========================================
# 3. 终极训练主程序 (Masked GAN 架构)
# ==========================================
def main():
    DEVICE = "cuda"
    dtype = torch.float16
    
    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    SAVE_DIR = "checkpoints_vla_masked_gan"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 1. 载入预训练基座模型 (VAE 彻底使用 FP32)
    vae = AutoencoderKL.from_pretrained(MODEL_PATH, subfolder="vae", torch_dtype=torch.float32).to(DEVICE).eval()
    unet = UNet2DConditionModel.from_pretrained(MODEL_PATH, subfolder="unet", torch_dtype=dtype).to(DEVICE).train()
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH, torch_dtype=dtype).to(DEVICE).eval()
    scheduler = DDPMScheduler.from_pretrained(MODEL_PATH, subfolder="scheduler")
    lpips_loss_fn = lpips.LPIPS(net='vgg').to(DEVICE).eval()
    
    # 2. 载入我们将要训练的组件
    encoder = AppearanceEncoderDINO().to(DEVICE)
    adapter = TextureAdapter().to(DEVICE)
    discriminator = TextureDiscriminator().to(DEVICE)
    
    # 💡 强烈建议：如果你有之前没加 GAN (即 v5_ep45) 训练出的好权重，请在这里预加载它们！
    # 这样可以跳过艰难的冷启动，直接进入修饰纹理细节的阶段。
    PRETRAINED_DIR = "checkpoints_vla_v5"
    if os.path.exists(f"{PRETRAINED_DIR}/encoder_v5_ep45.pth"):
        encoder.load_state_dict(torch.load(f"{PRETRAINED_DIR}/encoder_v5_ep45.pth", map_location=DEVICE))
        adapter.load_state_dict(torch.load(f"{PRETRAINED_DIR}/adapter_v5_ep45.pth", map_location=DEVICE))
        print("✅ 成功加载第一阶段预训练权重，直接进入 Masked GAN 微调阶段！")

    # 冻结无关参数
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.requires_grad_(False)
    lpips_loss_fn.requires_grad_(False)

    opt_G = torch.optim.AdamW(list(encoder.parameters()) + list(adapter.parameters()), lr=1e-5)
    opt_D = torch.optim.AdamW(discriminator.parameters(), lr=4e-5)
    scaler = torch.amp.GradScaler('cuda')

    dataloader = DataLoader(TextureDataset("/data/wyt/vla_rl_train/training/libero_texture_dataset"), batch_size=1, shuffle=True, drop_last=True)
    
    # SDXL 时间步和分辨率标记 (修复了尺寸错乱 BUG)
    add_cond = {"text_embeds": torch.zeros((1, 1280), device=DEVICE, dtype=dtype), 
                "time_ids": torch.tensor([[256.0, 256.0, 0.0, 0.0, 256.0, 256.0]], device=DEVICE, dtype=dtype)}

    print("🚀 局部遮蔽对抗训练启动 (Masked DINOv2 + SDXL + PatchGAN)...")
    for epoch in range(50):
        pb = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch in pb:
            orig, dist = batch["original"].to(DEVICE), batch["distorted"].to(DEVICE)
            edge, mask = batch["edges"].to(DEVICE, dtype=dtype), batch["table_mask"].to(DEVICE)
            
            # ==================================
            # 阶段一：生成器前向推导
            # ==================================
            opt_G.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=False):
                # VAE 纯 FP32 计算
                latents = vae.encode(orig.float()).latent_dist.sample() * vae.config.scaling_factor
                latent_mask = F.interpolate(mask.float(), size=latents.shape[2:], mode='nearest')
            
            with torch.amp.autocast('cuda'):
                z_map = encoder(orig, dist)
                tex_context = adapter(z_map)
                ctx = torch.cat([torch.zeros((1, 76, 2048), device=DEVICE, dtype=dtype), tex_context.to(dtype)], dim=1)
                
                t = torch.randint(0, 1000, (1,), device=DEVICE).long()
                noise = torch.randn_like(latents.to(dtype))
                noisy = scheduler.add_noise(latents.to(dtype), noise, t)
                
                down, mid = controlnet(noisy, t, ctx, controlnet_cond=edge, added_cond_kwargs=add_cond, return_dict=False)
                pred = unet(noisy, t, ctx, down_block_additional_residuals=down, mid_block_additional_residual=mid, added_cond_kwargs=add_cond).sample
                
                sqrt_alpha = (scheduler.alphas_cumprod[t]**0.5).view(-1,1,1,1).clamp(min=1e-6)
                sqrt_one_minus = ((1 - scheduler.alphas_cumprod[t])**0.5).view(-1,1,1,1)
                pred_x0 = (noisy - sqrt_one_minus * pred) / sqrt_alpha
            
            with torch.amp.autocast('cuda', enabled=False):
                # 夹逼数值范围，并完全解码出 RGB 图像供判别器使用
                safe_pred_x0 = torch.clamp(pred_x0.float() / vae.config.scaling_factor, -100.0, 100.0)
                fake = torch.clamp(vae.decode(safe_pred_x0).sample, -1.0, 1.0)

            # ==================================
            # 阶段二：计算生成器 (G) 复合损失
            # ==================================
            with torch.amp.autocast('cuda', enabled=False):
                # 1. Latent Masked L1 物理结构重建损失
                loss_recon = (F.l1_loss(pred_x0.float(), latents.float(), reduction='none') * latent_mask).mean()
                
                # 2. 🌟 最新核心：遮蔽背景后给判别器看
                masked_fake_for_G = fake.float() * mask.float() 
                fake_score_for_G = discriminator(masked_fake_for_G, z_map.detach().float())
                loss_G_adv = F.binary_cross_entropy_with_logits(fake_score_for_G, torch.ones_like(fake_score_for_G))
                
                # 3. LPIPS 视觉感知损失 (全局)
                loss_lpips = lpips_loss_fn(fake.float(), orig.float()).mean()
                
                loss_G = 10.0 * loss_recon + 1.0 * loss_lpips + 0.5 * loss_G_adv

            scaler.scale(loss_G).backward()
            scaler.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(adapter.parameters()), 1.0)
            scaler.step(opt_G)
            
            # ==================================
            # 阶段三：计算判别器 (D) 损失
            # ==================================
            opt_D.zero_grad()
            with torch.amp.autocast('cuda', enabled=False):
                orig.requires_grad_(True) 
                
                # 🌟 最新核心：判别器在训练时，也只能看纯粹的“桌面区域”
                masked_orig = orig.float() * mask.float()
                masked_fake = fake.detach().float() * mask.float()
                
                real_score = discriminator(masked_orig, z_map.detach().float())
                fake_score = discriminator(masked_fake, z_map.detach().float())
                
                loss_D_real = F.binary_cross_entropy_with_logits(real_score, torch.ones_like(real_score))
                loss_D_fake = F.binary_cross_entropy_with_logits(fake_score, torch.zeros_like(fake_score))
                loss_D = (loss_D_real + loss_D_fake) * 0.5
                
                # R1 梯度惩罚针对真实图像原件计算，维持博弈稳定
                grad_real = torch.autograd.grad(outputs=real_score.sum(), inputs=orig, create_graph=True)[0]
                grad_penalty = (grad_real.view(grad_real.size(0), -1).norm(2, dim=1) ** 2).mean()
                loss_D += 10.0 * grad_penalty

            scaler.scale(loss_D).backward()
            scaler.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            scaler.step(opt_D)
            scaler.update()

            # --- 刷新输出面板 ---
            pb.set_postfix({
                "G_rec": f"{loss_recon.item():.3f}",
                "G_adv": f"{loss_G_adv.item():.3f}",
                "LPIPS": f"{loss_lpips.item():.3f}",
                "D_loss": f"{loss_D.item():.3f}"
            })

        # 定期保存权重
        if epoch % 5 == 0:
            torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder_masked_ep{epoch}.pth")
            torch.save(adapter.state_dict(), f"{SAVE_DIR}/adapter_masked_ep{epoch}.pth")
            torch.save(discriminator.state_dict(), f"{SAVE_DIR}/disc_masked_ep{epoch}.pth")

if __name__ == "__main__":
    main()  