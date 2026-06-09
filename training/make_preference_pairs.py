import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import json
import gc
from PIL import Image
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from tqdm.auto import tqdm

# ==================== 1. 模型结构定义 (直接内置，解决导入失败) ====================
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

# 动态加载基础定义
try:
    from train_tex_lora import AppearanceEncoderDINO, TextureDataset
except ImportError:
    print("❌ 致命错误：请确保 train_tex_lora.py 在当前目录或 PYTHONPATH 中。")
    exit()

class InferenceTextureDataset(TextureDataset):
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        dist_np, orig_np = data['obs_dist'], data['obs_base']
        dist = torch.from_numpy(dist_np).float().permute(2, 0, 1) / 127.5 - 1.0
        orig = torch.from_numpy(orig_np).float().permute(2, 0, 1) / 127.5 - 1.0
        gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edge_np = cv2.Canny(blurred, 50, 150)
        edge = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1) / 255.0
        mask_np = data['table_mask'].astype(np.uint8)
        mask = torch.from_numpy(mask_np).float() / 255.0 
        return {"distorted": dist, "original": orig, "edges": edge, "table_mask": mask.unsqueeze(0)}

# ==================== 2. 核心生成引擎 ====================
def run_repair(img_o, img_d, edge, mask_tensor, models, device, conditioning_scale):
    vae, unet, controlnet, scheduler, encoder, adapter = models
    
    with torch.no_grad():
        z_map = encoder(img_o, img_d)
        context = adapter(z_map).to(dtype=torch.float16)
        edge = edge.to(dtype=torch.float16)
        
        # 统一使用全零 Text Embeds (因为我们的 Adapter 已经包含了视觉特征)
        # 但 Chosen 和 Rejected 的区别在于我们对 Conditioning Scale 的模拟和指令标记
        add_cond = {
            "text_embeds": torch.zeros((1, 1280), device=device, dtype=torch.float16),
            "time_ids": torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=device, dtype=torch.float32)
        }

        latents = torch.randn((1, 4, 32, 32), device=device, dtype=torch.float16)
        scheduler.set_timesteps(30)

        for t in scheduler.timesteps:
            down, mid = controlnet(
                latents, t, 
                encoder_hidden_states=context, 
                controlnet_cond=edge, 
                conditioning_scale=conditioning_scale, 
                added_cond_kwargs=add_cond, 
                return_dict=False
            )
            noise_pred = unet(latents, t, encoder_hidden_states=context, 
                             down_block_additional_residuals=down, 
                             mid_block_additional_residual=mid, 
                             added_cond_kwargs=add_cond).sample
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        img_fix = vae.decode(latents / vae.config.scaling_factor).sample
        img_fix = (img_fix / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
        img_fix = (img_fix * 255).astype(np.uint8)

        # 掩码融合逻辑
        dist_raw = ((img_d[0].cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        mask_3d = np.stack([mask_tensor[0].cpu().numpy().squeeze()]*3, axis=-1)
        mask_3d = cv2.GaussianBlur(mask_3d, (3, 3), 0)
        final_res = (img_fix * mask_3d + dist_raw * (1.0 - mask_3d)).astype(np.uint8)
        return final_res

# ==================== 3. 主程序 ====================
def main():
    # --- 路径配置 ---
    SDXL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CN_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    # 修改这一行
    SAVE_DIR = "/data/wyt/vla_rl_train/training/preference_samples"
    DEVICE = "cuda:0"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 加载模型
    print("⏳ 正在加载模型组件...")
    vae = AutoencoderKL.from_pretrained(SDXL_PATH, subfolder="vae", torch_dtype=torch.float16).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(SDXL_PATH, subfolder="unet", torch_dtype=torch.float16).to(DEVICE)
    controlnet = ControlNetModel.from_pretrained(CN_PATH, torch_dtype=torch.float16).to(DEVICE)
    scheduler = DDIMScheduler.from_pretrained(SDXL_PATH, subfolder="scheduler")
    
    encoder = AppearanceEncoderDINO(texture_dim=6).to(DEVICE).eval()
    encoder.load_state_dict(torch.load("checkpoints_vla_v5/encoder_v5_ep45.pth", map_location=DEVICE))
    adapter = TextureAdapter(texture_dim=6).to(DEVICE).eval()
    adapter.load_state_dict(torch.load("checkpoints_vla_v5/adapter_v5_ep45.pth", map_location=DEVICE))
    
    models = (vae, unet, controlnet, scheduler, encoder, adapter)
    dataset = InferenceTextureDataset(NPZ_DIR)

    # 定义我们要比较的指令对
    CHOSEN_P = "Restore the surface texture by strictly following the visual patterns of the reference image and removing artifacts."
    REJECTED_P = "Remove all color blocks and smooth the table surface to restore the wooden texture."

    results_jsonl = []

    # 生成 20 组对比数据
    for i in tqdm(range(20), desc="生成偏好对对比图"):
        idx = np.random.randint(len(dataset))
        batch = dataset[idx]
        img_o = batch["original"].unsqueeze(0).to(DEVICE)
        img_d = batch["distorted"].unsqueeze(0).to(DEVICE)
        edge = batch["edges"].unsqueeze(0).to(DEVICE)
        mask = batch["table_mask"]

        # 生成优选版 (Scale较高，强调保真)
        res_chosen = run_repair(img_o, img_d, edge, mask, models, DEVICE, conditioning_scale=1.5)
        # 生成拒绝版 (Scale较低或逻辑偏移，模拟抹除纹理的行为)
        res_rejected = run_repair(img_o, img_d, edge, mask, models, DEVICE, conditioning_scale=1.0)

        # 拼接展示图: 损坏 | 原始 | Chosen | Rejected
        def to_vis(t): return ((t[0].cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        
        combined = np.hstack([
            to_vis(img_d), 
            to_vis(img_o), 
            cv2.resize(res_chosen, (256, 256)), 
            cv2.resize(res_rejected, (256, 256))
        ])
        
        # 标注文字
        cv2.putText(combined, "DIST", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, "ORIG", (266, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, "CHOSEN (Fidelity)", (522, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, "REJECT (Smoothing)", (778, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        save_path = f"{SAVE_DIR}/pair_{i}.png"
        Image.fromarray(combined).save(save_path)

        # 记录到 JSONL
        results_jsonl.append({
            "distorted": f"dist_{i}.png", 
            "original": f"orig_{i}.png",
            "chosen_prompt": CHOSEN_P,
            "rejected_prompt": REJECTED_P
        })

    with open("preference_pairs.jsonl", "w") as f:
        for entry in results_jsonl:
            f.write(json.dumps(entry) + "\n")

    print(f"\n✨ 完成！对比图已存至 {SAVE_DIR}，JSONL 数据已生成。")

if __name__ == "__main__":
    main()