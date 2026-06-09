import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import lpips
import datetime # 🌟 新增：用于自动生成时间戳文件夹
from torch.utils.data import Dataset, DataLoader
from diffusers import ControlNetModel, UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from tqdm.auto import tqdm

# ==========================================
# 0. 可微分边缘提取算子 (消灭残影的基石)
# ==========================================
class EdgeAlignmentLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        k_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('weight_x', k_x)
        self.register_buffer('weight_y', k_y)

    def forward(self, pred, target, mask):
        p_g = pred.mean(dim=1, keepdim=True)
        t_g = target.mean(dim=1, keepdim=True)
        
        p_x = F.conv2d(p_g, self.weight_x, padding=1)
        p_y = F.conv2d(p_g, self.weight_y, padding=1)
        t_x = F.conv2d(t_g, self.weight_x, padding=1)
        t_y = F.conv2d(t_g, self.weight_y, padding=1)
        
        loss_x = (F.l1_loss(p_x, t_x, reduction='none') * mask).mean()
        loss_y = (F.l1_loss(p_y, t_y, reduction='none') * mask).mean()
        return loss_x + loss_y

# ==========================================
# 1. 核心网络组件
# ==========================================
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(texture_dim, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, sd_embed_dim, kernel_size=1), nn.LayerNorm([sd_embed_dim, 32, 32]) 
        )
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, z_map):
        return self.proj(z_map).flatten(2).permute(0, 2, 1)

class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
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
            def process_layer(layer_output):
                b, t, c = layer_output.shape
                return layer_output.reshape(b, 32, 32, c).permute(0, 3, 1, 2).contiguous()
            f_o = torch.cat([process_layer(layers_o[i]) for i in [4, 2, 0]], dim=1)
            f_d = torch.cat([process_layer(layers_d[i]) for i in [4, 2, 0]], dim=1)
        return self.projection(torch.cat([f_o, f_d], dim=1))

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
        tex_feat = F.interpolate(self.tex_proj(z_tex), size=img_feat.shape[2:], mode='bilinear')
        return self.final(torch.cat([img_feat, tex_feat], dim=1))

# ==========================================
# 2. 数据集读取 (🌟 你的神级逻辑落地)
# ==========================================
class TextureDataset(Dataset):
    def __init__(self, npz_dir):
        self.files = [os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')]
    def __len__(self): return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        dist_np, orig_np = data['obs_dist'], data['obs_base']
        
        dist = torch.from_numpy(dist_np).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np).float().permute(2, 0, 1) / 127.5 - 1.0
        
        # 1. 提取扰动图像 (dist) 的 Canny 边缘给 ControlNet
        gray_dist = cv2.cvtColor(dist_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray_dist, (5, 5), 0)
        edge_np = cv2.Canny(blurred, 50, 150) 
        edge = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1) / 255.0
        
        # 🌟 2. 核心大招：动态生成紧紧框住扰动图 (dist) 物体的掩码！
        # 通过轮廓发现和填充，将 Canny 边缘变成实心的物体掩码
        contours, _ = cv2.findContours(edge_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(edge_np)
        cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)
        
        # 膨胀一下，确保把残影边缘全部包裹进去
        kernel = np.ones((15, 15), np.uint8)
        dist_obj_mask_np = cv2.dilate(filled_mask | edge_np, kernel, iterations=1)
        dist_obj_mask = torch.from_numpy((dist_obj_mask_np > 0).astype(np.float32)).unsqueeze(0)
        
        mask_np = data['table_mask'].astype(np.uint8)
        table_mask = torch.from_numpy(mask_np).float() / 255.0 

        return {
            "distorted": dist, 
            "original": orig, 
            "edges": edge, 
            "table_mask": table_mask.unsqueeze(0),
            "dist_obj_mask": dist_obj_mask # 传入新提取的完美物体掩码
        }

# ==========================================
# 3. 终极对齐训练主程序
# ==========================================
def main():
    DEVICE = "cuda"
    dtype = torch.float16
    
    # 🌟 自动生成带时间戳的文件夹，每次运行永不覆盖！
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    SAVE_DIR = f"run_{timestamp}_checkpoints"
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"📁 权重将保存在: {SAVE_DIR}")

    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"

    vae = AutoencoderKL.from_pretrained(MODEL_PATH, subfolder="vae", torch_dtype=torch.float32).to(DEVICE).eval()
    unet = UNet2DConditionModel.from_pretrained(MODEL_PATH, subfolder="unet", torch_dtype=dtype).to(DEVICE).train()
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_PATH, torch_dtype=dtype).to(DEVICE).eval()
    scheduler = DDPMScheduler.from_pretrained(MODEL_PATH, subfolder="scheduler")
    
    lpips_loss_fn = lpips.LPIPS(net='vgg').to(DEVICE).eval()
    edge_loss_fn = EdgeAlignmentLoss().to(DEVICE).eval() 
    
    encoder = AppearanceEncoderDINO().to(DEVICE)
    adapter = TextureAdapter().to(DEVICE)
    discriminator = TextureDiscriminator().to(DEVICE)
    
    PRETRAINED_DIR = "checkpoints_vla_masked_gan"
    if os.path.exists(f"{PRETRAINED_DIR}/encoder_masked_ep45.pth"):
        encoder.load_state_dict(torch.load(f"{PRETRAINED_DIR}/encoder_masked_ep45.pth", map_location=DEVICE))
        adapter.load_state_dict(torch.load(f"{PRETRAINED_DIR}/adapter_masked_ep45.pth", map_location=DEVICE))
        discriminator.load_state_dict(torch.load(f"{PRETRAINED_DIR}/disc_masked_ep45.pth", map_location=DEVICE))
        print("✅ 成功继承 Masked GAN 权重！")

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.requires_grad_(False)
    lpips_loss_fn.requires_grad_(False)
    edge_loss_fn.requires_grad_(False)

    opt_G = torch.optim.AdamW(list(encoder.parameters()) + list(adapter.parameters()), lr=5e-6) 
    opt_D = torch.optim.AdamW(discriminator.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler('cuda')

    dataloader = DataLoader(TextureDataset("/data/wyt/vla_rl_train/training/libero_texture_dataset"), batch_size=1, shuffle=True, drop_last=True)
    add_cond = {"text_embeds": torch.zeros((1, 1280), device=DEVICE, dtype=dtype), 
                "time_ids": torch.tensor([[256.0, 256.0, 0.0, 0.0, 256.0, 256.0]], device=DEVICE, dtype=dtype)}

    print("🚀 无缝对齐训练启动 (精准锁定扰动图边界)...")
    for epoch in range(30):
        pb = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch in pb:
            orig, dist = batch["original"].to(DEVICE), batch["distorted"].to(DEVICE)
            edge, table_mask = batch["edges"].to(DEVICE, dtype=dtype), batch["table_mask"].to(DEVICE)
            dist_obj_mask = batch["dist_obj_mask"].to(DEVICE)
            
            # 🌟 绝妙逻辑：安全的桌子区域 = (是桌子) 且 (没有被新的扰动物体遮挡)
            safe_table_mask = table_mask * (1.0 - dist_obj_mask)
            
            # ==================================
            # 阶段一：纯净双潜空间编码 (杜绝重影)
            # ==================================
            opt_G.zero_grad()
            with torch.amp.autocast('cuda', enabled=False):
                # 将两张自然图像分别编码，绝不制造拼图怪物！
                latents_orig = vae.encode(orig.float()).latent_dist.sample() * vae.config.scaling_factor
                latents_dist = vae.encode(dist.float()).latent_dist.sample() * vae.config.scaling_factor
                
                latent_table_mask = F.interpolate(safe_table_mask.float(), size=latents_orig.shape[2:], mode='nearest')
                latent_dist_obj_mask = F.interpolate(dist_obj_mask.float(), size=latents_orig.shape[2:], mode='nearest')
            
            with torch.amp.autocast('cuda'):
                z_map = encoder(orig, dist)
                tex_context = adapter(z_map)
                ctx = torch.cat([torch.zeros((1, 76, 2048), device=DEVICE, dtype=dtype), tex_context.to(dtype)], dim=1)
                
                t = torch.randint(0, 1000, (1,), device=DEVICE).long()
                noise = torch.randn_like(latents_orig.to(dtype))
                # 以 orig 潜特征作为底噪
                noisy = scheduler.add_noise(latents_orig.to(dtype), noise, t)
                
                down, mid = controlnet(noisy, t, ctx, controlnet_cond=edge, added_cond_kwargs=add_cond, return_dict=False)
                pred = unet(noisy, t, ctx, down_block_additional_residuals=down, mid_block_additional_residual=mid, added_cond_kwargs=add_cond).sample
                
                sqrt_alpha = (scheduler.alphas_cumprod[t]**0.5).view(-1,1,1,1).clamp(min=1e-6)
                sqrt_one_minus = ((1 - scheduler.alphas_cumprod[t])**0.5).view(-1,1,1,1)
                pred_x0_latent = (noisy - sqrt_one_minus * pred) / sqrt_alpha
            
            with torch.amp.autocast('cuda', enabled=False):
                safe_pred_x0 = torch.clamp(pred_x0_latent.float() / vae.config.scaling_factor, -100.0, 100.0)
                fake = torch.clamp(vae.decode(safe_pred_x0).sample, -1.0, 1.0)

            # ==================================
            # 阶段二：生成器混合策略约束
            # ==================================
            with torch.amp.autocast('cuda', enabled=False):
                # 1. 安全桌面区域：只在没有新物体的地方学习 orig 木纹
                loss_table_recon = (F.l1_loss(pred_x0_latent.float(), latents_orig.float(), reduction='none') * latent_table_mask).mean()
                
                # GAN 判别器也只评判安全的桌面，不评判物体，避免梯度渗透
                masked_fake_for_G = fake.float() * safe_table_mask.float() 
                loss_G_adv = F.binary_cross_entropy_with_logits(
                    discriminator(masked_fake_for_G, z_map.detach().float()), 
                    torch.ones_like(discriminator(masked_fake_for_G, z_map.detach().float()))
                )
                
                # 2. 🌟 物体区域：目标 100% 切换为 dist！框住扰动图！
                # 潜空间逼近 dist
                loss_obj_l1 = (F.l1_loss(pred_x0_latent.float(), latents_dist.float(), reduction='none') * latent_dist_obj_mask).mean()
                # RGB 空间边缘对齐 dist
                loss_obj_edge = edge_loss_fn(fake.float(), dist.float(), dist_obj_mask.float())
                
                loss_object_align = 5.0 * loss_obj_l1 + 2.0 * loss_obj_edge
                
                # 3. 综合感知损失 (仅对安全桌子算 LPIPS 以维持高级质感)
                loss_lpips = (lpips_loss_fn(fake.float(), orig.float()) * safe_table_mask.float()).mean()
                
                loss_G = 10.0 * loss_table_recon + loss_object_align + 1.0 * loss_lpips + 0.5 * loss_G_adv

            scaler.scale(loss_G).backward()
            scaler.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(adapter.parameters()), 1.0)
            scaler.step(opt_G)
            
            # ==================================
            # 阶段三：判别器 (保持蒙眼)
            # ==================================
            opt_D.zero_grad()
            with torch.amp.autocast('cuda', enabled=False):
                orig.requires_grad_(True) 
                
                # 判别器只吃 safe_table_mask，完全看不见物体！
                masked_orig = orig.float() * safe_table_mask.float()
                masked_fake = fake.detach().float() * safe_table_mask.float()
                
                real_score = discriminator(masked_orig, z_map.detach().float())
                fake_score = discriminator(masked_fake, z_map.detach().float())
                
                loss_D_real = F.binary_cross_entropy_with_logits(real_score, torch.ones_like(real_score))
                loss_D_fake = F.binary_cross_entropy_with_logits(fake_score, torch.zeros_like(fake_score))
                loss_D = (loss_D_real + loss_D_fake) * 0.5
                
                grad_real = torch.autograd.grad(outputs=real_score.sum(), inputs=orig, create_graph=True)[0]
                grad_penalty = (grad_real.view(grad_real.size(0), -1).norm(2, dim=1) ** 2).mean()
                loss_D += 10.0 * grad_penalty

            scaler.scale(loss_D).backward()
            scaler.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            scaler.step(opt_D)
            scaler.update()

            pb.set_postfix({
                "G_obj": f"{loss_object_align.item():.3f}",
                "G_adv": f"{loss_G_adv.item():.3f}",
                "D_loss": f"{loss_D.item():.3f}"
            })

        # 实时存一份 latest
        torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder_ult_latest.pth")
        torch.save(adapter.state_dict(), f"{SAVE_DIR}/adapter_ult_latest.pth")
        torch.save(discriminator.state_dict(), f"{SAVE_DIR}/disc_ult_latest.pth")
        
        if epoch % 5 == 0:
            torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder_ult_ep{epoch}.pth")
            torch.save(adapter.state_dict(), f"{SAVE_DIR}/adapter_ult_ep{epoch}.pth")
            torch.save(discriminator.state_dict(), f"{SAVE_DIR}/disc_ult_ep{epoch}.pth")

if __name__ == "__main__":
    main()