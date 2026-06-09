import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# --- 1. 结构升级：带有“物理引导”的提取器 ---
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.embed_dim = 1536 
        
        self.projection = nn.Sequential(
            nn.Conv2d(self.embed_dim, 512, kernel_size=3, padding=1),
            nn.GroupNorm(16, 512),
            nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )

    def forward(self, x_orig, x_dist, seg_mask=None):
        # --- 🌟 改动 1：对比度增强 (强制放大纹理差异) ---
        def enhance(x):
            return (x - x.mean()) / (x.std() + 1e-6)
        
        # 计算物理差分掩码
        diff = torch.abs(x_orig - x_dist).mean(dim=1, keepdim=True)
        hard_mask_16 = F.interpolate((diff > 0.08).float(), size=(16, 16), mode='bilinear')

        x_o = F.interpolate(enhance(x_orig), size=(224, 224), mode='bilinear')
        x_d = F.interpolate(enhance(x_dist), size=(224, 224), mode='bilinear')
        
        with torch.no_grad():
            layers_o = self.backbone.get_intermediate_layers(x_o, n=4)
            layers_d = self.backbone.get_intermediate_layers(x_d, n=4)
            f_o = torch.cat([layers_o[1].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2),
                             layers_o[3].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)], dim=1)
            f_d = torch.cat([layers_d[1].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2),
                             layers_d[3].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)], dim=1)
            f_combined = torch.cat([f_o, f_d], dim=1) 

        # --- 🌟 改动 2：特征级物理屏蔽 ---
        # 如果提供了 seg_mask，直接在特征维度把机械臂“挖掉”
        if seg_mask is not None:
            sm_16 = F.interpolate(seg_mask.float(), size=(16, 16), mode='nearest')
            f_combined = f_combined * (1.0 - sm_16) # 机械臂特征清零
        
        # 只让模型在物理上有差异的地方产生响应
        f_combined = f_combined * hard_mask_16

        z_map_local = self.projection(f_combined)
        z_global = F.adaptive_avg_pool2d(z_map_local, (1, 1))
        # 调低全局注入比例，防止背景糊
        z_map_final = z_map_local * 0.8 + z_global.expand(-1, -1, 16, 16) * 0.2
        return z_map_final

# --- 2. 核心：绿色轮廓生成报告 (带像素级微调) ---
def run_visual_final(weights_path="best_encoder_pro_max_final.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AppearanceEncoderDINO(texture_dim=6).to(device).eval()
    
    if os.path.exists(weights_path):
        encoder.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
        print("✅ 侦探权重已加载")

    # 数据加载逻辑
    DATA_PATH = "/data/wyt/vla_rl_train/training/libero_texture_dataset/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_table_7.npz"
    data = np.load(DATA_PATH)
    img_o_np, img_d_np = data['obs_base'], data['obs_dist']
    seg_mask_np = data.get('seg_mask', np.zeros(img_o_np.shape[:2]))

    t_o = torch.from_numpy(img_o_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 127.5 - 1.0
    t_d = torch.from_numpy(img_d_np).permute(2, 0, 1).float().unsqueeze(0).to(device) / 127.5 - 1.0
    s_m = torch.from_numpy(seg_mask_np).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        z_map = encoder(t_o, t_d, seg_mask=s_m)
        z_mag = torch.norm(z_map, dim=1).squeeze().cpu().numpy()
        
    # --- 🌟 改动 3：像素级后处理 ---
    # 缩放并归一化
    z_mag_res = cv2.resize(z_mag, (256, 256))
    z_mag_norm = (z_mag_res - z_mag_res.min()) / (z_mag_res.max() - z_mag_res.min() + 1e-8)
    
    # 1. 语义排除机械臂
    z_mag_norm[seg_mask_np > 0] = 0
    
    # 2. 物理掩码：计算真实像素差异
    pixel_diff = np.abs(img_o_np.astype(float) - img_d_np.astype(float)).mean(axis=-1)
    pixel_mask = (pixel_diff > 15).astype(np.float32) # 只要变动过小的像素一律抹除
    
    # 3. 最终判定：模型认为有材质差异 且 物理上确实变了
    final_binary = ((z_mag_norm > 0.4) & (pixel_mask > 0.5)).astype(np.uint8)

    # 绘制绿边
    contours, _ = cv2.findContours(final_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    res_img = img_d_np.copy()
    cv2.drawContours(res_img, contours, -1, (0, 255, 0), 2)

    # 保存
    plt.figure(figsize=(10,10))
    plt.imshow(res_img)
    plt.axis('off')
    plt.title("Texture Change Mask (Final Correction)")
    plt.savefig("detect_fixed.png", bbox_inches='tight')
    print("🏁 修正后的结果已保存至: detect_fixed.png")

if __name__ == "__main__":
    run_visual_final()