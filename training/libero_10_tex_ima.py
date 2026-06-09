import os
import shutil

# --- 路徑配置 ---
# 1. 你存放對比圖的文件夾 (之前 find 出來的結果)
IMG_SRC_DIR = "/data/wyt/vla_rl_train/training/libero_10_texture_results"
# 2. 你存放 .npz 的新數據集文件夾
DATASET_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"

if not os.path.exists(DATASET_DIR):
    print(f"❌ 找不到數據集文件夾: {DATASET_DIR}")
    exit()

# 獲取所有已經生成的 npz 文件名 (去掉後綴)
npz_files = [f.replace(".npz", "") for f in os.listdir(DATASET_DIR) if f.endswith(".npz")]

print(f"📂 檢測到 {len(npz_files)} 個 NPZ 文件，開始匹配圖像...")

count = 0
for base_name in npz_files:
    # 這裡匹配你之前生成對比圖時的命名規則
    # 假設之前的圖叫 cmp_任務名_table_X.png 或類似格式
    # 我們嘗試尋找包含 base_name 的圖片
    potential_img_name = f"cmp_{base_name}.png" 
    src_path = os.path.join(IMG_SRC_DIR, potential_img_name)
    
    if os.path.exists(src_path):
        # 複製到新目錄，並改名為與 npz 一致，方便文件管理器排序
        dst_path = os.path.join(DATASET_DIR, f"{base_name}.png")
        shutil.copy(src_path, dst_path)
        count += 1
    else:
        # 如果沒找到 cmp_ 開頭的，試試直接匹配
        src_path_alt = os.path.join(IMG_SRC_DIR, f"{base_name}.png")
        if os.path.exists(src_path_alt):
            shutil.copy(src_path_alt, os.path.join(DATASET_DIR, f"{base_name}.png"))
            count += 1

print(f"✨ 同步完成！共成功配對並複製了 {count} 張圖像。")
print(f"現在你可以去 {DATASET_DIR} 輸入 `ls` 看看效果了。")