import os
import numpy as np
import cv2
import shutil
from tqdm import tqdm

def main():
    # --- 配置路径 ---
    DATA_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"
    QUARANTINE_DIR = "./quarantine_data"  # 有问题的数据会被移到这里
    DEBUG_IMG_DIR = "./quarantine_visuals" # 存放有问题数据的可视化对比图，方便你人工抽查
    
    # 容忍阈值 (0-255)：平均每个像素相差多少算作“脏数据”
    # 建议设在 15.0 - 25.0 之间。数值越小越严格。
    THRESHOLD = 20.0 

    os.makedirs(QUARANTINE_DIR, exist_ok=True)
    os.makedirs(DEBUG_IMG_DIR, exist_ok=True)

    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]
    print(f"🔍 开始扫描数据集，共发现 {len(files)} 个文件...")

    bad_count = 0

    for file_name in tqdm(files, desc="排雷进度"):
        file_path = os.path.join(DATA_DIR, file_name)
        
        try:
            data = np.load(file_path)
            img_d = data['obs_dist'] # [H, W, 3] 0-255
            img_o = data['obs_base'] # [H, W, 3] 0-255
            
            # mask 中桌面是 255 (或大数值)，物体是 0
            mask_raw = data['table_mask'].squeeze()
            
            # 提取物体掩码：将桌面变成 0，物体变成 1
            obj_mask = np.where(mask_raw < 127, 1.0, 0.0)
            
            # 如果整张图没有物体（纯桌面），跳过
            obj_pixel_count = np.sum(obj_mask)
            if obj_pixel_count < 100: 
                continue

            # 扩展为 3 通道以便与图像相乘
            obj_mask_3d = np.stack([obj_mask]*3, axis=-1)
            
            # 提取两张图的纯物体区域
            obj_only_d = img_d.astype(np.float32) * obj_mask_3d
            obj_only_o = img_o.astype(np.float32) * obj_mask_3d

            # 计算物体区域的平均绝对误差 (MAE)
            pixel_diff = np.abs(obj_only_d - obj_only_o)
            mae = np.sum(pixel_diff) / (obj_pixel_count * 3)

            # 🚨 触发警报：如果误差超过阈值，说明物体对不上！
            if mae > THRESHOLD:
                bad_count += 1
                
                # 1. 生成对比图保存下来，供你人工看乐子/复核
                # 拼接：扰动图 | 误差热力图 | 原图
                diff_heatmap = cv2.applyColorMap(np.clip(pixel_diff.mean(axis=-1) * 5, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                vis_img = np.hstack([
                    cv2.cvtColor(img_d, cv2.COLOR_RGB2BGR), 
                    diff_heatmap, 
                    cv2.cvtColor(img_o, cv2.COLOR_RGB2BGR)
                ])
                cv2.putText(vis_img, f"Error: {mae:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imwrite(os.path.join(DEBUG_IMG_DIR, f"bad_{file_name}.png"), vis_img)
                
                # 2. 将有毒的 npz 文件移出训练集，丢进隔离区
                shutil.move(file_path, os.path.join(QUARANTINE_DIR, file_name))
                
        except Exception as e:
            print(f"⚠️ 读取文件 {file_name} 失败: {e}")

    print("\n" + "="*40)
    print(f"✅ 排雷完成！")
    print(f"总计扫描: {len(files)} 个文件")
    print(f"揪出坏数据: {bad_count} 个文件")
    print(f"坏数据已移动至: {QUARANTINE_DIR}")
    print(f"坏数据诊断图已保存至: {DEBUG_IMG_DIR}")
    print("="*40)

if __name__ == "__main__":
    main()