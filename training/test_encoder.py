import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import glob
from train_ae import AppearanceEncoder  # 直接從訓練腳本導入，確保結構一致

def get_latest_weights(pattern="appearance_encoder_v*.pth"):
    """自動搜尋目錄下版本號最高的權重文件"""
    files = glob.glob(pattern)
    if not files:
        # 如果找不到 v4，嘗試找特定的微調權重
        files = glob.glob("appearance_encoder_finetuned.pth")
    
    if not files:
        return None
    # 按修改時間排序，取最新的
    files.sort(key=os.path.getmtime)
    return files[-1]

def test_and_visualize():
    # --- 1. 環境與模型配置 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = "/data/wyt/vla_rl_train/training/libero_texture_dataset"
    
    # 自動搜尋權重
    weights_path = get_latest_weights()
    
    # 初始化模型 (V4 差分架構)
    model = AppearanceEncoder(texture_dim=6).to(device)
    
    if weights_path and os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"✅ 成功加載最新權重: {weights_path}")
    else:
        print(f"⚠️ 警告: 未找到權重文件，將使用隨機初始化進行測試。")
    
    model.eval()

    # --- 2. 數據讀取 ---
    npz_files = [f for f in os.listdir(data_dir) if f.endswith('.npz')]
    if not npz_files:
        print(f"❌ 錯誤: 在 {data_dir} 中找不到數據。")
        return
    
    # 隨機挑選一個樣本進行測試
    sample_path = os.path.join(data_dir, npz_files[np.random.randint(len(npz_files))])
    data = np.load(sample_path, allow_pickle=True)
    
    img_orig = data['obs_base']
    # 識別擾動圖 Key
    img_dist_key = next((k for k in data.keys() if k != 'obs_base' and 'task' not in k), list(data.keys())[1])
    img_dist = data[img_dist_key]

    print(f"🔍 正在測試檔案: {os.path.basename(sample_path)}")
    print(f"🔍 對比模式: 'obs_base' vs '{img_dist_key}'")

    # --- 3. V4 差分推理邏輯 ---
    def preprocess(img):
        if len(img.shape) == 4: img = img[0]
        img_res = cv2.resize(img, (224, 224))
        # 轉換為 Tensor [1, 3, 224, 224]
        t = torch.from_numpy(img_res).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        return t

    with torch.no_grad():
        # V4 核心：同時輸入兩張圖
        t_orig = preprocess(img_orig)
        t_dist = preprocess(img_dist)
        
        # 得到 [1, 6, 7, 7] 的特徵圖
        z_diff_map = model(t_orig, t_dist)
        
        # 計算特徵能量 (Norm)
        diff = torch.norm(z_diff_map, dim=1).squeeze().cpu().numpy()

    # --- 4. 高級掩碼生成與過濾 (結合像素級差異) ---
    # A. 特徵圖上採樣
    diff_up = cv2.resize(diff, (img_orig.shape[1], img_orig.shape[0]), interpolation=cv2.INTER_CUBIC)
    
    # B. 引入像素級物理過濾 (解決陰影問題)
    pixel_diff = cv2.absdiff(img_orig, img_dist)
    pixel_diff_gray = cv2.cvtColor(pixel_diff, cv2.COLOR_BGR2GRAY)
    _, physical_gate = cv2.threshold(pixel_diff_gray, 35, 255, cv2.THRESH_BINARY)
    
    # C. 融合：特徵差異 * 物理門控
    diff_final = diff_up * (physical_gate / 255.0)
    
    # D. 歸一化與平滑
    diff_norm = (diff_final - diff_final.min()) / (diff_final.max() - diff_final.min() + 1e-8)
    diff_smoothed = cv2.GaussianBlur(diff_norm, (15, 15), 0)
    
    # E. 生成二值化掩碼 (用於畫綠色區域)
    _, binary_mask = cv2.threshold((diff_smoothed * 255).astype(np.uint8), 80, 255, cv2.THRESH_BINARY)

    # --- 5. 視覺化疊加 ---
    result_overlay = img_orig.copy()
    # 填充半透明綠色
    green_overlay = np.zeros_like(img_orig)
    green_overlay[binary_mask > 0] = [0, 255, 0]
    cv2.addWeighted(result_overlay, 0.7, green_overlay, 0.3, 0, result_overlay)
    # 畫邊框
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result_overlay, contours, -1, (0, 255, 0), 2)

    # --- 6. 繪製面板 ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    axes[0].imshow(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Original (Clean)")
    axes[1].imshow(cv2.cvtColor(img_dist, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"2. Perturbed ({img_dist_key})")
    axes[2].imshow(cv2.cvtColor(result_overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title("3. V4 Hybrid Perception Mask")
    
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    
    save_path = "v4_perception_result.png"
    plt.savefig(save_path, dpi=200)
    print(f"✨ 測試完成！請查看可視化結果: {save_path}")

if __name__ == "__main__":
    test_and_visualize()