import os
import torch
import numpy as np
import cv2
from PIL import Image
import glob
import random
import torch.nn as nn
import torch.nn.functional as F

# 1. 导入咱们刚刚封装好的黑盒 API
from restoration_api import RestorationAPI

# 2. 定义 DINO
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.projection = nn.Sequential(
            nn.Conv2d(2304, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512), nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )
    def forward(self, x_orig, x_dist):
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear', align_corners=False)
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear', align_corners=False)
        layers_o = self.backbone.get_intermediate_layers(x_o, n=5)
        layers_d = self.backbone.get_intermediate_layers(x_d, n=5)
        def p(l): return l.reshape(l.shape[0], 32, 32, -1).permute(0, 3, 1, 2).contiguous()
        f = torch.cat([p(layers_o[i]) for i in [4, 2, 0]] + [p(layers_d[i]) for i in [4, 2, 0]], dim=1)
        return self.projection(f)

def main():
    DEVICE = "cuda:3"
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    ENCODER_WEIGHTS = "checkpoints_vla_v5/encoder_v5_ep45.pth" # 👈 关键权重

    print("🔍 正在启动真实的 API 验货程序...")

    # 1. 实例化生成器黑盒
    api = RestorationAPI(device=DEVICE)
    
    # 2. 实例化 DINO 并【加载权重】！
    dino = AppearanceEncoderDINO().to(DEVICE).eval()
    if os.path.exists(ENCODER_WEIGHTS):
        dino.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location=DEVICE))
        print("✅ 成功加载 DINO Encoder 权重！(再也不会乱码了)")
    else:
        print(f"❌ 致命错误：找不到 {ENCODER_WEIGHTS}")
        return

    # 3. 随机挑一张真实数据
    npz_files = glob.glob(os.path.join(NPZ_DIR, "*.npz"))
    npz_path = random.choice(npz_files)
    data = np.load(npz_path)
    
    img_dist_np = data['obs_dist'].astype(np.uint8)
    img_orig_np = data['obs_base'].astype(np.uint8)
    mask_np = data['table_mask'].astype(np.uint8)

    # 4. 提取真正的完美 z_map
    img_orig_tensor = torch.from_numpy(img_orig_np).float().permute(2,0,1).unsqueeze(0).to(DEVICE) / 127.5 - 1.0
    img_dist_tensor = torch.from_numpy(img_dist_np).float().permute(2,0,1).unsqueeze(0).to(DEVICE) / 127.5 - 1.0
    
    with torch.no_grad():
        perfect_z_map = dino(img_orig_tensor, img_dist_tensor)

    print(f"✅ 准备好真实测试数据：{os.path.basename(npz_path)}")
    print("--- 正在呼叫 API 进行修复 ---")
    
    restored_img_np = api(z_map=perfect_z_map, img_dist_np=img_dist_np, mask_np=mask_np)

    # 5. 拼接并保存
    dist_resized = cv2.resize(img_dist_np, (256, 256))
    orig_resized = cv2.resize(img_orig_np, (256, 256))
    
    triple_combined = np.hstack([dist_resized, restored_img_np, orig_resized])
    save_name = "api_real_test_result.png"
    Image.fromarray(triple_combined).save(save_name)
    
    print("="*60)
    print(f"🎉 修复完成！三图对比已保存至: {save_name}")
    print("="*60)

if __name__ == "__main__":
    main()