import numpy as np
import os

def super_inspect(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 找不到文件: {file_path}")
        return

    # 加载数据，使用 allow_pickle 处理可能的对象类型
    data = np.load(file_path, allow_pickle=True)
    
    print(f"\n{'='*60}")
    print(f"🔍 深度探测报告: {os.path.basename(file_path)}")
    print(f"{'='*60}\n")

    for key in data.keys():
        val = data[key]
        print(f"📂 【Key: {key}】")
        
        # 1. 基本维度信息
        print(f"   ├─ 类型 (Dtype): {val.dtype}")
        print(f"   ├─ 形状 (Shape): {val.shape}")
        
        # 2. 针对图像/数值数据的细致观察 (obs_base, obs_dist)
        if isinstance(val, np.ndarray) and val.size > 1 and np.issubdtype(val.dtype, np.number):
            print(f"   ├─ 数值范围: [{val.min()}, {val.max()}]")
            print(f"   ├─ 平均值: {val.mean():.4f}")
            print(f"   ├─ 是否包含空值 (NaN): {np.isnan(val).any()}")
            # 维度分析
            if val.ndim == 3:
                print(f"   └─ 维度解读: 这是一个 H={val.shape[0]}, W={val.shape[1]}, C={val.shape[2]} 的图像")
            else:
                print(f"   └─ 维度解读: 秩为 {val.ndim} 的数值矩阵")

        # 3. 针对标量/文本数据的细致观察 (task_name, bddl_file)
        else:
            # 尝试解包 numpy 标量
            content = val.item() if hasattr(val, 'item') else val
            # 处理字符串编码
            if isinstance(content, bytes):
                content = content.decode('utf-8')
            print(f"   ├─ 具体内容: \"{content}\"")
            print(f"   └─ 数据解读: 这是一个描述性字符串标量")
        
        print("-" * 30)

    print(f"\n{'='*60}")
    print("✅ 探测结束")

if __name__ == "__main__":
    path = "/data/wyt/vla_rl_train/training/libero_texture_dataset/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_table_1.npz"
    super_inspect(path)