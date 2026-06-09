import os
import glob
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from tqdm.auto import tqdm
from torch.utils.data import Dataset

# ==============================================================================
# 1. 核心网络组件 (纯净单步架构)
# ==============================================================================
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(texture_dim, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, sd_embed_dim, kernel_size=1), nn.LayerNorm([sd_embed_dim, 32, 32]) 
        )
    def forward(self, z_map):
        h = self.proj(z_map)
        h = h.flatten(2).permute(0, 2, 1) 
        return h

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

# ==============================================================================
# 2. 推理 API (信任模型，直接生成)
# ==============================================================================
class TextureRestorationAPI:
    def __init__(self, base_model_path, controlnet_path, weights_dir, epoch, device="cuda"):
        self.device = device
        self.dtype = torch.float16
        print(f"🔧 [API] 正在从 {weights_dir} 初始化直接复合修复引擎...")
        
        self.vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(base_model_path, subfolder="unet", torch_dtype=self.dtype).to(device).eval()
        self.controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=self.dtype).to(device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(base_model_path, subfolder="scheduler")
        
        self.encoder = AppearanceEncoderDINO(texture_dim=6).to(device).eval()
        self.adapter = TextureAdapter(texture_dim=6).to(device).eval()
        self.discriminator = TextureDiscriminator(in_channels=3, tex_dim=6).to(device).eval()
        
        # 🌟 适配新训练程序的命名规则：_ult_ep
        enc_path = os.path.join(weights_dir, f"encoder_ult_ep{epoch}.pth")
        adp_path = os.path.join(weights_dir, f"adapter_ult_ep{epoch}.pth")
        disc_path = os.path.join(weights_dir, f"disc_ult_ep{epoch}.pth")
        
        try:
            self.encoder.load_state_dict(torch.load(enc_path, map_location=device))
            self.adapter.load_state_dict(torch.load(adp_path, map_location=device))
            self.discriminator.load_state_dict(torch.load(disc_path, map_location=device))
            print(f"✅ [API] 成功加载最新复合对齐权重 Epoch {epoch}！")
        except Exception as e:
            print(f"❌ [API] 加载权重失败: {e}")

        self.add_cond = {
            "text_embeds": torch.zeros((1, 1280), device=device, dtype=self.dtype),
            "time_ids": torch.tensor([[256.0, 256.0, 0.0, 0.0, 256.0, 256.0]], device=device, dtype=self.dtype)
        }

    @torch.no_grad()
    def inspect_quality(self, restored_tensor, z_map, table_mask_tensor):
        masked_restored = restored_tensor.float() * table_mask_tensor.float()
        raw_score = self.discriminator(masked_restored, z_map.float())
        prob = torch.sigmoid(raw_score).mean().item()
        return prob * 100.0

    @torch.no_grad()
    def restore(self, img_d, img_o, edge, table_mask_np, steps=30, control_scale=1.2):
        z_map = self.encoder(img_o, img_d)
        context = self.adapter(z_map).to(self.dtype)
        
        # 🌟 彻底抛弃潜空间融合，直接生成完美图像
        latents = torch.randn((1, 4, 32, 32), device=self.device, dtype=self.dtype)
        self.scheduler.set_timesteps(steps)
        
        for t in tqdm(self.scheduler.timesteps, desc="✨ [API] 复合场景直出中", leave=False):
            down, mid = self.controlnet(
                latents, t, 
                encoder_hidden_states=context, 
                controlnet_cond=edge.to(self.dtype), 
                conditioning_scale=control_scale, 
                added_cond_kwargs=self.add_cond, return_dict=False
            )
            noise_pred = self.unet(
                latents, t, 
                encoder_hidden_states=context, 
                down_block_additional_residuals=down, 
                mid_block_additional_residual=mid, 
                added_cond_kwargs=self.add_cond
            ).sample
            
            # 标准纯净去噪，无任何强制掩码干预
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample
            
        image_fixed_tensor = torch.clamp(self.vae.decode((latents / self.vae.config.scaling_factor).float()).sample, -1.0, 1.0)
        
        # 质检打分
        table_mask_tensor = torch.from_numpy(table_mask_np).to(self.device).view(1, 1, 256, 256)
        quality_score = self.inspect_quality(image_fixed_tensor, z_map, table_mask_tensor)
        
        image_fixed_np = (image_fixed_tensor / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
        final_result = (image_fixed_np * 255).astype(np.uint8)
        
        return final_result, quality_score

# ==============================================================================
# 3. 数据集 (完美提取扰动图像边缘)
# ==============================================================================
class InferenceTextureDataset(Dataset):
    def __init__(self, npz_dir):
        self.files = [os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')]
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        dist_np, orig_np = data['obs_dist'], data['obs_base']
        
        dist = torch.from_numpy(dist_np).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np).float().permute(2, 0, 1) / 127.5 - 1.0
        
        # 保持使用扰动图像 (dist_np) 提取边缘
        gray = cv2.cvtColor(dist_np, cv2.COLOR_RGB2GRAY)
        edge_np = cv2.Canny(gray, 50, 150) 
        edge = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1) / 255.0
        
        mask_raw = data["table_mask"].astype(np.uint8)
        mask_np = np.where(mask_raw > 127, 1.0, 0.0).astype(np.float32)
        
        return {"distorted": dist, "original": orig, "edges": edge, "mask_np": mask_np}

# ==============================================================================
# 4. 自动运行入口
# ==============================================================================
def main():
    # 🌟 自动扫描当前目录下所有时间戳文件夹，找出最新创建的一个
    run_dirs = glob.glob("run_*_checkpoints")
    if not run_dirs:
        print("❌ 错误：没有找到任何带有时间戳的训练文件夹！")
        return
        
    LATEST_DIR = max(run_dirs, key=os.path.getmtime)
    print(f"📁 锁定最新训练文件夹: {LATEST_DIR}")
    
    # 在最新文件夹内寻找最大的 epoch 编号
    search_pattern = os.path.join(LATEST_DIR, "encoder_ult_ep*.pth")
    weight_files = glob.glob(search_pattern)
    
    if not weight_files:
        print(f"❌ 错误：在 {LATEST_DIR} 中没有找到权重！")
        return
        
    epochs = [int(re.search(r'ep(\d+)\.pth', f).group(1)) for f in weight_files]
    LATEST_EPOCH = max(epochs)
    
    print(f"🔍 自动检测到最佳复合权重: Epoch {LATEST_EPOCH}")

    API = TextureRestorationAPI(
        base_model_path="/data/wyt-stream/stable-diffusion-xl-base-1.0",
        controlnet_path="/data/wyt-stream/controlnet-canny-sdxl-1.0",
        weights_dir=LATEST_DIR, 
        epoch=LATEST_EPOCH, 
        device="cuda"
    )
    
    dataset = InferenceTextureDataset("/data/wyt/vla_rl_train/training/libero_texture_dataset/")
    all_results = []

    for i in range(3): 
        idx = np.random.randint(len(dataset))
        print(f"\n🎨 正在执行复合直出 (样本 ID: {idx})...")
        batch = dataset[idx]
        
        img_d = batch["distorted"].unsqueeze(0).to("cuda") 
        img_o = batch["original"].unsqueeze(0).to("cuda") 
        edge = batch["edges"].unsqueeze(0).to("cuda") 
        mask_np = batch["mask_np"]

        final_img, score = API.restore(img_d, img_o, edge, mask_np)

        def to_vis(t):
            return ((t[0].cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            
        row = np.hstack([to_vis(img_d), final_img, to_vis(img_o)])
        cv2.putText(row, f"Score: {score:.1f}", (256 + 10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        all_results.append(row)

    final_grid = np.vstack(all_results)
    save_path = "visual_composite_final.png"
    Image.fromarray(final_grid).save(save_path)
    print(f"\n✨ 全部测试完成！长图已保存至: {save_path}")

if __name__ == "__main__":
    main()