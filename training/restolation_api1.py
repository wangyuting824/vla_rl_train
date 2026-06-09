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
# 1. 核心网络组件（与 train_gan.py 完全一致，直接复制）
# ==============================================================================
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(texture_dim, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, sd_embed_dim, kernel_size=1), nn.LayerNorm([sd_embed_dim, 32, 32])
        )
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

# ==============================================================================
# 2. RestorationAPI
#
#  修复了训练模式与推理模式的签名冲突：
#
#  【训练模式 - 文档2 train_gan.py 调用方式】
#    api(img_o_np, img_dist_np, table_mask_np)
#    → 内部自己用 encoder 提取 z_map
#
#  【推理模式 - 文档5 test_full_pipeline.py / train_ppo.py 调用方式】
#    api(z_map=z_map, img_dist_np=img_dist_np, mask_np=mask_np)
#    → 外部已经算好 z_map（来自 Bridge），直接用
#
#  统一方案：__call__ 检测是否传入 z_map，
#            传入则直接用（推理模式），
#            不传入则自己提取（训练模式）。
# ==============================================================================
class RestorationAPI:
    def __init__(self,
                 device="cuda:3",
                 sdxl_path="/data/wyt-stream/stable-diffusion-xl-base-1.0",
                 controlnet_path="/data/wyt-stream/controlnet-canny-sdxl-1.0",
                 weights_dir="",
                 epoch=0):

        self.device = device
        self.dtype = torch.float16
        print(f"🚀 初始化 Restoration API 于 {self.device}...")

        self.vae        = AutoencoderKL.from_pretrained(sdxl_path, subfolder="vae",
                            torch_dtype=torch.float32).to(self.device).eval()
        self.unet       = UNet2DConditionModel.from_pretrained(sdxl_path, subfolder="unet",
                            torch_dtype=self.dtype).to(self.device).eval()
        self.controlnet = ControlNetModel.from_pretrained(controlnet_path,
                            torch_dtype=self.dtype).to(self.device).eval()
        self.scheduler  = DDIMScheduler.from_pretrained(sdxl_path, subfolder="scheduler")

        self.encoder       = AppearanceEncoderDINO(texture_dim=6).to(self.device).eval()
        self.adapter       = TextureAdapter().to(self.device).eval()
        self.discriminator = TextureDiscriminator().to(self.device).eval()

        # 加载权重
        if weights_dir:
            enc_path  = os.path.join(weights_dir, f"encoder_ult_ep{epoch}.pth")
            adp_path  = os.path.join(weights_dir, f"adapter_ult_ep{epoch}.pth")
            disc_path = os.path.join(weights_dir, f"disc_ult_ep{epoch}.pth")
            try:
                self.encoder.load_state_dict(
                    torch.load(enc_path, map_location=device))
                self.adapter.load_state_dict(
                    torch.load(adp_path, map_location=device))
                self.discriminator.load_state_dict(
                    torch.load(disc_path, map_location=device))
                print("✅ encoder / adapter / discriminator 权重加载成功")
            except Exception as e:
                print(f"❌ 权重加载失败: {e}")

        self.add_cond = {
            "text_embeds": torch.zeros((1, 1280), device=self.device, dtype=self.dtype),
            "time_ids":    torch.tensor([[256., 256., 0., 0., 256., 256.]],
                                        device=self.device, dtype=self.dtype)
        }

    # ------------------------------------------------------------------
    # 内部：判别器质检（只看桌面区域）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _inspect_quality(self, restored_tensor, z_map, table_mask_np):
        h, w = restored_tensor.shape[2:]
        mask_t = torch.from_numpy(table_mask_np).to(self.device).float()
        mask_t = F.interpolate(mask_t.view(1, 1, *table_mask_np.shape), size=(h, w), mode='nearest')
        masked = restored_tensor.float() * mask_t
        score  = torch.sigmoid(self.discriminator(masked, z_map.float())).mean().item()
        return score * 100.0

    # ------------------------------------------------------------------
    # 内部：单次 DDIM 生成
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _generate_once(self, context, edge_tensor, num_inference_steps):
        latents = torch.randn((1, 4, 32, 32), device=self.device, dtype=self.dtype)
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.scheduler.timesteps:
            down, mid = self.controlnet(
                latents, t,
                encoder_hidden_states=context,
                controlnet_cond=edge_tensor,
                conditioning_scale=0.8,          # 第5课修正值，原1.2偏高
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

        image_tensor = torch.clamp(
            self.vae.decode((latents / self.vae.config.scaling_factor).float()).sample,
            -1.0, 1.0
        )
        return image_tensor

    # ------------------------------------------------------------------
    # 公共入口：同时支持训练模式和推理模式
    #
    # 训练模式（文档2）：
    #   api(img_o_np, img_dist_np, table_mask_np)
    #
    # 推理模式（文档5）：
    #   api(z_map=z_map, img_dist_np=img_dist_np, mask_np=mask_np)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self,
                 # 训练模式位置参数
                 img_o_np=None,
                 img_dist_np=None,
                 table_mask_np=None,
                 # 推理模式关键字参数
                 z_map=None,
                 mask_np=None,
                 # 公共参数
                 num_inference_steps=30,
                 max_retries=3,
                 threshold=35.0):

        # ---- 参数归一化 ----
        # 推理模式：外部传 z_map + mask_np
        if z_map is not None:
            assert img_dist_np is not None, "推理模式需要提供 img_dist_np"
            mask_used = mask_np if mask_np is not None else table_mask_np
            assert mask_used is not None, "需要提供 mask_np 或 table_mask_np"
            external_z_map = z_map  # 已经是 tensor [1,6,32,32]
        # 训练模式：内部用 encoder 提取 z_map
        else:
            assert img_o_np is not None and img_dist_np is not None, \
                "训练模式需要提供 img_o_np 和 img_dist_np"
            mask_used = table_mask_np
            assert mask_used is not None, "需要提供 table_mask_np"
            external_z_map = None

        # ---- Canny 边缘（只看扰动图）----
        gray    = cv2.cvtColor(img_dist_np, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edge_np = cv2.Canny(blurred, 50, 150)
        edge_tensor = (torch.from_numpy(edge_np).float()
                       .unsqueeze(0).repeat(3,1,1).unsqueeze(0)
                       .to(self.device, dtype=self.dtype) / 255.0)

        # ---- 准备图像 tensor ----
        def to_tensor(np_img):
            return (torch.from_numpy(np_img).float()
                    .permute(2,0,1).unsqueeze(0).to(self.device) / 127.5 - 1.0)

        img_dist_t = to_tensor(img_dist_np)

        # ---- 提取 z_map ----
        if external_z_map is not None:
            # 推理模式：直接使用外部 z_map（来自 Bridge）
            z_map_used = external_z_map.to(self.device, dtype=torch.float32)
        else:
            # 训练模式：用 encoder 提取
            img_o_t    = to_tensor(img_o_np)
            z_map_used = self.encoder(img_o_t, img_dist_t)

        context = self.adapter(z_map_used).to(self.dtype)

        # ---- 生成 + 质检循环 ----
        best_img   = None
        best_score = -1.0

        for attempt in range(max_retries):
            image_tensor  = self._generate_once(context, edge_tensor, num_inference_steps)
            current_score = self._inspect_quality(image_tensor, z_map_used, mask_used)

            if current_score > best_score:
                best_score = current_score
                best_img   = image_tensor

            print(f"📊 质检 尝试{attempt+1}/{max_retries}: {current_score:.1f}/100")

            if current_score >= threshold:
                print(f"✅ 达标 (>={threshold})，输出当前图像")
                break
            else:
                print(f"⚠️  未达标，重新撒点重修")

        # ---- 解码输出 ----
        image_np = (best_img[0] / 2 + 0.5).clamp(0,1).cpu().permute(1,2,0).numpy()
        image_np = (image_np * 255.0).round().astype(np.uint8)
        image_np = cv2.resize(image_np, (img_dist_np.shape[1], img_dist_np.shape[0]))

        return image_np, best_score


# ==============================================================================
# 3. 推理数据集（同文档3，不变）
# ==============================================================================
class InferenceTextureDataset(Dataset):
    def __init__(self, npz_dir):
        self.files = [os.path.join(npz_dir, f)
                      for f in os.listdir(npz_dir) if f.endswith('.npz')]
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        mask_raw = data["table_mask"].astype(np.uint8)
        mask_np  = np.where(mask_raw > 127, 1.0, 0.0).astype(np.float32)
        return {"distorted": data['obs_dist'], "original": data['obs_base'], "mask_np": mask_np}


# ==============================================================================
# 4. 自检入口（同文档3，不变）
# ==============================================================================
def main():
    run_dirs = glob.glob("run_*_checkpoints")
    if not run_dirs:
        print("❌ 没有找到时间戳文件夹"); return

    LATEST_DIR = max(run_dirs, key=os.path.getmtime)
    weight_files = glob.glob(os.path.join(LATEST_DIR, "encoder_ult_ep*.pth"))
    if not weight_files:
        print(f"❌ 在 {LATEST_DIR} 没有找到权重"); return

    LATEST_EPOCH = max(int(re.search(r'ep(\d+)\.pth', f).group(1)) for f in weight_files)
    print(f"🔍 使用权重: {LATEST_DIR}  Epoch {LATEST_EPOCH}")

    API = RestorationAPI(device="cuda",
                         sdxl_path="/data/wyt-stream/stable-diffusion-xl-base-1.0",
                         controlnet_path="/data/wyt-stream/controlnet-canny-sdxl-1.0",
                         weights_dir=LATEST_DIR, epoch=LATEST_EPOCH)

    dataset = InferenceTextureDataset("/data/wyt/vla_rl_train/training/libero_texture_dataset/")
    all_results = []

    for _ in range(3):
        idx   = np.random.randint(len(dataset))
        batch = dataset[idx]
        final_img, score = API(
            img_o_np=batch["original"],
            img_dist_np=batch["distorted"],
            table_mask_np=batch["mask_np"],
            num_inference_steps=30, max_retries=3, threshold=35.0
        )
        row = np.hstack([batch["distorted"], final_img, batch["original"]])
        cv2.putText(row, f"Score:{score:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        all_results.append(row)

    Image.fromarray(np.vstack(all_results)).save("visual_api_test.png")
    print("✨ 测试完成，结果保存至 visual_api_test.png")


if __name__ == "__main__":
    main()