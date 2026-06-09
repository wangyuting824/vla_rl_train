import torch
import torch.nn as nn
import numpy as np
import cv2
import os
import random
from PIL import Image
# --- 1. 確保能匯入你的模型結構 ---
# 假設你的 appearance_encoder.py 在當前目錄
from appearance_encoder import AppearanceEncoder

def preprocess_image(img_array, device, target_size=(224, 224)):
    """將 numpy 陣列轉為模型所需的 Tensor"""
    img_pil = Image.fromarray(img_array).convert("RGB").resize(target_size)
    # 歸一化到 [-1, 1], 尺寸 [1, 3, 224, 224]
    img_tensor = (torch.from_numpy(np.array(img_pil)).float().permute(2,0,1).unsqueeze(0).to(device) / 127.5 - 1.0)
    img_tensor.requires_grad = True # 開啟梯度追蹤
    return img_tensor, np.array(img_pil)

def generate_heatmap(encoder, img_tensor, original_cv, device, dim_idx):
    """為特定 DNA 維度生成熱力圖"""
    encoder.zero_grad()
    # 前向傳播
    dna_output = encoder(img_tensor) # [1, 6]
    # 針對第 dim_idx 個 DNA 維度求導
    loss = dna_output[0, dim_idx]
    loss.backward(retain_graph=True)
    
    # 獲取梯度的絕對值
    if img_tensor.grad is None: return None
    grad = img_tensor.grad.data.abs().cpu().numpy()[0] # [3, 224, 224]
    # 取 RGB 三個通道的最大貢獻
    grad = np.max(grad, axis=0) 
    
    # 歸一化與平滑
    grad = cv2.GaussianBlur(grad, (7, 7), 0)
    # 防止除以零
    grad_min, grad_max = grad.min(), grad.max()
    if grad_max - grad_min > 1e-8:
        grad = (grad - grad_min) / (grad_max - grad_min)
    else:
        grad = np.zeros_like(grad)
    
    # 生成彩色熱力圖
    heatmap = cv2.applyColorMap(np.uint8(255 * grad), cv2.COLORMAP_JET)
    # 將原圖轉為 BGR 以便 cv2 疊加
    bg_img = cv2.cvtColor(original_cv, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(bg_img, 0.5, heatmap, 0.5, 0)
    
    # 清除梯度
    img_tensor.grad.zero_()
    return overlay

def visualize_pair_attention():
    # --- 配置路徑與設備 ---
    DEVICE = "cuda:0" if torch.cuda.device_count() > 0 else "cpu"
    DATA_DIR = "/data/wyt/vla_rl_train/data/final_tex_dataset_pairs"
    # ⚠️ 請確保此路徑有權重文件，或者修改為你的實際路徑
    ENCODER_PATH = "checkpoints/encoder_ep50.pth" 
    OUTPUT_NAME = "pair_attention_report.png"
    TEXTURE_DIM = 6 # 你的 DNA 維度

    if not os.path.exists(ENCODER_PATH):
        print(f"❌ 錯誤：找不到權重文件 {ENCODER_PATH}。請先完成訓練。")
        return

    # --- 1. 加載模型 ---
    print(f"⏳ 正在加載模型: {ENCODER_PATH} ...")
    encoder = AppearanceEncoder(texture_dim=TEXTURE_DIM).to(DEVICE)
    # 允許 map_location 到當前設備
    encoder.load_state_dict(torch.load(ENCODER_PATH, map_location=DEVICE))
    encoder.train() # 設為 train 模式才能計算對輸入的梯度

    # --- 2. 隨機選取一個配對數據 ---
    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]
    if not npz_files:
        print(f"❌ 錯誤：數據目錄 {DATA_DIR} 是空的。")
        return
    target_npz = random.choice(npz_files)
    print(f"🎲 隨機選取樣本: {target_npz}")
    
    data = np.load(os.path.join(DATA_DIR, target_npz))
    
    # --- 3. 處理 Original (基準木紋) ---
    ori_tensor, ori_cv = preprocess_image(data['original'], DEVICE)
    ori_heatmaps = []
    print(f"🔥 正在計算 Original 的 Attention Map...")
    for i in range(TEXTURE_DIM):
        heatmap = generate_heatmap(encoder, ori_tensor, ori_cv, DEVICE, i)
        ori_heatmaps.append(heatmap)

    # --- 4. 處理 Distorted (材質擾動) ---
    dist_tensor, dist_cv = preprocess_image(data['distorted'], DEVICE)
    dist_heatmaps = []
    print(f"🔥 正在計算 Distorted 的 Attention Map...")
    for i in range(TEXTURE_DIM):
        heatmap = generate_heatmap(encoder, dist_tensor, dist_cv, DEVICE, i)
        dist_heatmaps.append(heatmap)

    # --- 5. 拼接大圖報告 ---
    # 結構：
    # Row 1: Original | Ori_Dim0 | Ori_Dim1 | Ori_Dim2 | Ori_Dim3 | Ori_Dim4 | Ori_Dim5
    # Row 2: Distorted| Dist_Dim0| Dist_Dim1| Dist_Dim2| Dist_Dim3| Dist_Dim4| Dist_Dim5
    
    # 將 RGB 原圖轉為 BGR 用於拼接
    ori_bgr = cv2.cvtColor(ori_cv, cv2.COLOR_RGB2BGR)
    dist_bgr = cv2.cvtColor(dist_cv, cv2.COLOR_RGB2BGR)
    
    row1 = np.hstack([ori_bgr] + ori_heatmaps)
    row2 = np.hstack([dist_bgr] + dist_heatmaps)
    
    final_report = np.vstack([row1, row2])
    
    # 添加簡單的文字標註 (可選)
    # cv2.putText(final_report, f"Source: {target_npz}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imwrite(OUTPUT_NAME, final_report)
    print(f"✅ 視覺化成功！報告已保存至: {os.getcwd()}/{OUTPUT_NAME}")

if __name__ == "__main__":
    visualize_pair_attention()