import sys
import os

# --- 1. 庫掛載路徑 (已驗證成功) ---
LIBERO_PARENT = "/data/wyt/LIBERO-plus-main/LIBERO-plus-main"
if LIBERO_PARENT not in sys.path:
    sys.path.insert(0, LIBERO_PARENT)

try:
    import numpy as np
    import cv2
    from libero.libero.envs import OffScreenRenderEnv
    print("✅ LIBERO 庫加載成功！")
except Exception as e:
    print(f"❌ 庫導入失敗: {e}")
    sys.exit()

# --- 2. BDDL 文件路徑 (根據 find 結果修正) ---
BDDL_DIR = "/data/wyt/bddl_files/libero_10" 
OUTPUT_DIR = "libero_10_texture_results"

if not os.path.exists(BDDL_DIR):
    print(f"❌ 找不到 BDDL 目錄: {BDDL_DIR}")
    sys.exit()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 3. 渲染函數 ---
def render_bddl(bddl_name):
    bddl_path = os.path.join(BDDL_DIR, bddl_name)
    
    # 1. 簡約啟動
    env = OffScreenRenderEnv(bddl_file_name=bddl_path)
    env.reset()
    
    img = None
    try:
        # 🌟 嘗試 A: 最直接的 robosuite 渲染方式
        # 在很多版本中，render 直接返回 agentview 的影像
        img = env.render()
        if img is not None and not isinstance(img, np.ndarray):
            # 如果返回的是其他對象，嘗試從中提取
            img = getattr(env, "agentview_image", None)
    except:
        pass

    if img is None:
        try:
            # 🌟 嘗試 B: 檢查是否有帶下劃線或不帶下劃線的觀測函數
            obs_func = getattr(env, "_get_observations", getattr(env, "get_observations", None))
            if obs_func:
                obs = obs_func()
                img = obs.get("agentview_image", None)
        except:
            pass

    if img is None:
        # 🌟 嘗試 C: 暴力從仿真器緩衝區抓取
        # 這是 MuJoCo 的底層渲染調用
        img = env.sim.render(width=256, height=256, camera_name="agentview")

    # 確保抓到了圖並處理格式
    if img is None:
        raise ValueError(f"無法從環境中提取影像：{bddl_name}")

    # 統一縮放並修正 Robosuite 經典的倒置問題
    if img.shape[0] != 256 or img.shape[1] != 256:
        img = cv2.resize(img, (256, 256))
    
    # 檢查是否需要翻轉（MuJoCo 渲染通常是上下倒置的）
    img = np.flipud(img) 
    
    env.close()
    return img

# --- 4. 執行邏輯 ---
files = [f for f in os.listdir(BDDL_DIR) if f.endswith(".bddl")]
# 找到所有基準 (original) 和 擾動 (distorted)
origs = [f for f in files if "_add_" in f or "_light_" in f]
dists = [f for f in files if "_table_" in f or "_tb_" in f]

print(f"📂 在 {BDDL_DIR} 中找到 {len(origs)} 個基準和 {len(dists)} 個擾動。")

for d_f in dists:
    # 提取任務 ID
    task_id = d_f.split("_table_")[0] if "_table_" in d_f else d_f.split("_tb_")[0]
    # 匹配對應的基準文件
    o_f = next((f for f in origs if task_id in f), None)
    
    if o_f:
        print(f"🚀 正在渲染對比圖: {task_id}")
        try:
            img_o = render_bddl(o_f)
            img_d = render_bddl(d_f)
            
            # 計算 Sobel 邊緣差異，找出材質變化區域
            g_o, g_d = cv2.cvtColor(img_o, cv2.COLOR_RGB2GRAY), cv2.cvtColor(img_d, cv2.COLOR_RGB2GRAY)
            s_o = cv2.addWeighted(cv2.Sobel(g_o, cv2.CV_32F, 1, 0), 0.5, cv2.Sobel(g_o, cv2.CV_32F, 0, 1), 0.5, 0)
            s_d = cv2.addWeighted(cv2.Sobel(g_d, cv2.CV_32F, 1, 0), 0.5, cv2.Sobel(g_d, cv2.CV_32F, 0, 1), 0.5, 0)
            mask = (np.abs(s_o - s_d) > 40).astype(np.uint8) * 255
            
            # 製作對比畫布: [基準圖] | [擾動圖] | [材質變化標註(綠色)]
            overlay = img_d.copy()
            overlay[mask > 0] = [0, 255, 0]
            
            canvas = np.hstack([img_o, img_d, overlay])
            save_path = os.path.join(OUTPUT_DIR, f"cmp_{d_f.replace('.bddl', '.png')}")
            cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print(f"⚠️ 渲染失敗 {d_f}: {e}")

print(f"\n✨ 完成！朕搞定了，對比圖都在這: {os.path.abspath(OUTPUT_DIR)}")