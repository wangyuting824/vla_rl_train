import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from tqdm.auto import tqdm

# ==================== 1. 纹理适配器 ====================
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

# ==================== 2. API 核心类 ====================
class RestorationAPI:
    def __init__(self, 
                 device="cuda:3",
                 sdxl_path="/data/wyt-stream/stable-diffusion-xl-base-1.0",
                 controlnet_path="/data/wyt-stream/controlnet-canny-sdxl-1.0",
                 adapter_weights="checkpoints_vla_v5/adapter_v5_ep45.pth"):
        
        self.device = device
        print(f"🚀 初始化 Restoration API (纯 FP32 模式) 于 {self.device}...")
        
        # 1. 加载 SDXL 核心组件 (全部保持 FP32)
        self.vae = AutoencoderKL.from_pretrained(sdxl_path, subfolder="vae").to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(sdxl_path, subfolder="unet").to(self.device)
        self.controlnet = ControlNetModel.from_pretrained(controlnet_path).to(self.device)
        self.scheduler = DDIMScheduler.from_pretrained(sdxl_path, subfolder="scheduler")
        
        # 冻结这些模型的梯度以防万一
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.controlnet.requires_grad_(False)

        # 2. 加载 Adapter
        self.adapter = TextureAdapter(texture_dim=6).to(self.device).eval()
        if os.path.exists(adapter_weights):
            self.adapter.load_state_dict(torch.load(adapter_weights, map_location=self.device))
            print("✅ Adapter 权重加载成功！")
        else:
            print(f"❌ 警告：未找到 Adapter 权重 {adapter_weights}")

        # SDXL 固定的条件输入 (FP32)
        self.add_cond = {
            "text_embeds": torch.zeros((1, 1280), device=self.device),
            "time_ids": torch.tensor([[1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]], device=self.device)
        }

        print("✨ Restoration API 准备就绪，可以接收调用。")

    @torch.no_grad()
    def __call__(self, z_map, img_dist_np, mask_np=None, num_inference_steps=30):
        """
        API 核心调用入口
        :param z_map: 物理控制特征 [1, 6, 32, 32] Tensor (来自 Bridge 或 DINO)
        :param img_dist_np: 扰动输入图 [H, W, 3] RGB numpy array (uint8)
        :param mask_np: 桌面掩码 [H, W] numpy array (uint8, 0 或 255)。如果不传则不进行局部融合
        :param num_inference_steps: 去噪步数，默认 30
        :return: 修复后的 RGB 图像 (numpy array, uint8)
        """
        # 1. 数据预处理：提取 Canny 边缘 (加入高斯抗干扰)
        gray = cv2.cvtColor(img_dist_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edge_np = cv2.Canny(blurred, 50, 150)
        edge_tensor = torch.from_numpy(edge_np).float().unsqueeze(0).repeat(3, 1, 1).unsqueeze(0).to(self.device) / 255.0

        # 2. 确保 z_map 在正确的设备上
        z_map = z_map.to(self.device)
        
        # 3. Adapter 生成上下文
        context = self.adapter(z_map)
        
        # 4. SDXL 推理循环
        latents = torch.randn((1, 4, 32, 32), device=self.device)
        self.scheduler.set_timesteps(num_inference_steps)

        for t in tqdm(self.scheduler.timesteps, desc="API 修复中", leave=False):
            down, mid = self.controlnet(
                latents, t, 
                encoder_hidden_states=context, 
                controlnet_cond=edge_tensor, 
                conditioning_scale=1.2,  # 增强轮廓约束
                added_cond_kwargs=self.add_cond, 
                return_dict=False
            )
            
            noise_pred = self.unet(
                latents, t, 
                encoder_hidden_states=context, 
                down_block_additional_residuals=down, 
                mid_block_additional_residual=mid, 
                added_cond_kwargs=self.add_cond
            ).sample
            
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # 5. VAE 解码
        image_fixed_raw = self.vae.decode(latents / self.vae.config.scaling_factor).sample
        image_fixed_tensor = (image_fixed_raw[0] / 2 + 0.5).clamp(0, 1)
        image_fixed = (image_fixed_tensor.cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        image_fixed = cv2.resize(image_fixed, (img_dist_np.shape[1], img_dist_np.shape[0]))

        # 6. Mask 结构保真融合 (如果有 Mask)
        if mask_np is not None:
            mask_3d = np.stack([mask_np]*3, axis=-1) / 255.0
            mask_3d = cv2.GaussianBlur(mask_3d, (3, 3), 0)
            # 桌面区域用生成的，非桌面区域保留原图的完好物体
            image_fixed = (image_fixed * mask_3d + img_dist_np * (1.0 - mask_3d)).astype(np.uint8)

        return image_fixed

# ==================== 3. 简单的内部测试模块 ====================
if __name__ == "__main__":
    # 模拟 RL 环境中调用 API 的过程
    api = RestorationAPI(device="cuda:3")
    
    # 我们随便捏造一个合法的假输入来测跑通性
    dummy_z_map = torch.randn(1, 6, 32, 32) # 在真实流程中，这来自 Text2VisualBridge
    dummy_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    dummy_mask = np.ones((256, 256), dtype=np.uint8) * 255
    
    print("\n--- 正在触发 API 调用 ---")
    result_img = api(dummy_z_map, dummy_img, dummy_mask)
    print(f"✅ API 成功返回结果！输出形状: {result_img.shape}, 数据类型: {result_img.dtype}")