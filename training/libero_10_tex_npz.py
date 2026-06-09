import os
import sys
import numpy as np
import cv2

# --- 1. 環境掛載 (沿用之前的成功經驗) ---
LIBERO_PARENT = "/data/wyt/LIBERO-plus-main/LIBERO-plus-main"
if LIBERO_PARENT not in sys.path:
    sys.path.insert(0, LIBERO_PARENT)

from libero.libero.envs import OffScreenRenderEnv

# --- 2. 路徑配置 ---
BDDL_DIR = "/data/wyt/bddl_files/libero_10"
# 新的數據集存放路徑
DATASET_SAVE_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"
os.makedirs(DATASET_SAVE_DIR, exist_ok=True)

# --- 3. 兼容性渲染函數 (使用我們測試成功的版本) ---
def get_env_image(bddl_path):
    try:
        # 只傳核心參數以避免 API 衝突
        env = OffScreenRenderEnv(bddl_file_name=bddl_path)
        env.reset()
        
        # 嘗試多種方式獲取影像
        img = None
        obs = env._get_observations() if hasattr(env, "_get_observations") else {}
        img = obs.get("agentview_image", None)
        
        if img is None:
            img = env.sim.render(width=256, height=256, camera_name="agentview")
            
        img = np.flipud(cv2.resize(img, (256, 256)))
        env.close()
        return img
    except Exception as e:
        print(f"❌ 渲染失敗 {os.path.basename(bddl_path)}: {e}")
        return None

# --- 4. 檢索與配對邏輯 ---
files = os.listdir(BDDL_DIR)
# 篩選擾動項 (僅限 table) 與 基準項 (add 或 light)
dist_files = [f for f in files if "_table_" in f and f.endswith(".bddl")]
base_files = [f for f in files if ("_add_" in f or "_light_" in f) and f.endswith(".bddl")]

print(f"🔍 檢索到 {len(dist_files)} 個 table 擾動文件。")

for d_f in dist_files:
    # 提取任務 ID (例如: KITCHEN_SCENE4_...)
    task_id = d_f.split("_table_")[0]
    # 尋找匹配的基準文件
    b_f = next((f for f in base_files if task_id in f), None)
    
    if b_f:
        print(f"📦 正在處理任務: {task_id}")
        
        # 獲取基準圖與擾動圖
        img_base = get_env_image(os.path.join(BDDL_DIR, b_f))
        img_dist = get_env_image(os.path.join(BDDL_DIR, d_f))
        
        if img_base is not None and img_dist is not None:
            # 生成存儲文件名 (保留任務名稱)
            save_name = d_f.replace(".bddl", ".npz")
            save_path = os.path.join(DATASET_SAVE_DIR, save_name)
            
            # 保存為 npz 格式，包含圖像數據與任務信息
            np.savez_compressed(
                save_path,
                obs_base=img_base,      # 基準圖像 (木紋桌)
                obs_dist=img_dist,      # 擾動圖像 (藍色/各色桌)
                task_name=task_id,      # 原始任務名
                bddl_file=d_f           # 對應的 BDDL 文件名
            )
            print(f"✅ 已保存: {save_name}")

print(f"\n✨ 數據集構建完成！存放於: {DATASET_SAVE_DIR}")