import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from sklearn.decomposition import PCA
from train_texture_projector import AppearanceEncoderDINO, NPZTextureDataset

def visualize_internal_z_map():
    # --- 1. 配置 ---
    MODEL_PATH = "best_encoder_table_final.pth"
    DATA_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    OUTPUT_DIR = "./internal_vis"
    DEVICE = torch.device("cuda")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 2. 加載模型與數據 ---
    encoder = AppearanceEncoderDINO(texture_dim=6).to(DEVICE).eval()
    encoder.load_state_dict(torch.load(MODEL_PATH))
    dataset = NPZTextureDataset(DATA_DIR)

    # 隨機抽取 5 個樣本
    indices = np.random.choice(len(dataset), 5, replace=False)

    print(f"🔍 正在提取內部特徵圖...")

    with torch.no_grad():
        for idx in indices:
            img_o, img_d, mask, _ = dataset[idx]
            
            # 修正歸一化：從 [-1, 1] 轉為 [0, 1] 給 DINO
            img_o_in = (img_o.unsqueeze(0).to(DEVICE) + 1.0) / 2.0
            img_d_in = (img_d.unsqueeze(0).to(DEVICE) + 1.0) / 2.0
            
            # 提取 6 維特徵圖 z_map: [1, 6, H, W]
            z_map = encoder(img_o_in, img_d_in)
            B, C, H, W = z_map.shape

            # --- 可視化方案 A: 激活強度 (Magnitude) ---
            mag = torch.norm(z_map, dim=1, keepdim=True)
            mag = F.interpolate(mag, size=(256, 256), mode='bilinear')
            mag_np = mag[0, 0].cpu().numpy()
            mag_vis = (mag_np / (mag_np.max() + 1e-6) * 255).astype(np.uint8)
            heatmap = cv2.applyColorMap(mag_vis, cv2.COLORMAP_JET)

            # --- 可視化方案 B: PCA 特徵分佈 (將 6 維轉為 RGB 顏色) ---
            z_flat = z_map.permute(0, 2, 3, 1).reshape(-1, 6).cpu().numpy()
            pca = PCA(n_components=3)
            z_rgb = pca.fit_transform(z_flat)
            # 歸一化到 0-255
            z_rgb = (z_rgb - z_rgb.min()) / (z_rgb.max() - z_rgb.min() + 1e-6)
            z_rgb = (z_rgb.reshape(H, W, 3) * 255).astype(np.uint8)
            z_rgb_up = cv2.resize(z_rgb, (256, 256), interpolation=cv2.INTER_NEAREST)

            # --- 拼接結果 ---
            # 原圖 | 掩碼 | PCA特徵圖 | 激活熱力圖
            vis_o = ((img_o.permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).astype(np.uint8)
            vis_mask = cv2.cvtColor((mask.numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            
            top = np.hstack([vis_o, vis_mask])
            bottom = np.hstack([z_rgb_up, heatmap])
            combined = np.vstack([top, bottom])

            save_path = os.path.join(OUTPUT_DIR, f"feat_{idx}.png")
            cv2.imwrite(save_path, combined)
            print(f"✅ 已保存特徵圖: {save_path}")

if __name__ == "__main__":
    visualize_internal_z_map()