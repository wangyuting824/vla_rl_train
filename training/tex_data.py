import os
import shutil
import re

# =====================================================================
# 配置路径
# =====================================================================
# 全局 BDDL 仓库 (全盘扫描的起点)
BDDL_BASE_DIR = "/data/wyt/bddl_files"

# 数据集文件夹 (严格按照这里的名字去抓人)
DATASET_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"

# 🎯 目标文件夹
TARGET_DIR = "/data/wyt/bddl_files/libero_grouped_tasks"

def main():
    print("="*50)
    print("🎯 开始执行【严格同名匹配】提取任务...")
    print("="*50)

    # 0. 毁灭重塑：删掉上次生成的错误文件夹
    if os.path.exists(TARGET_DIR):
        print(f"🗑️ 正在删除上次的旧文件夹: {TARGET_DIR}")
        shutil.rmtree(TARGET_DIR)
        print("✅ 旧文件夹已清理。")

    # 1. 建立全局 BDDL 文件雷达库 { "不带后缀的文件名" : "完整绝对路径" }
    print(f"\n📡 正在扫描 {BDDL_BASE_DIR} 下的所有子文件夹...")
    available_bddls = {}
    for root, dirs, files in os.walk(BDDL_BASE_DIR):
        for f in files:
            if f.endswith(".bddl"):
                basename = os.path.splitext(f)[0] # 去掉 .bddl
                available_bddls[basename] = os.path.join(root, f)
    print(f"✅ 雷达就绪，共发现 {len(available_bddls)} 个 BDDL 文件。")

    # 2. 获取目标名单
    if not os.path.exists(DATASET_DIR):
        print(f"❌ 找不到数据集文件夹: {DATASET_DIR}")
        return

    dataset_files = [f for f in os.listdir(DATASET_DIR) if f.endswith(('.npz', '.png'))]
    dataset_names = set(os.path.splitext(f)[0] for f in dataset_files)
    print(f"📁 从数据集中提取出 {len(dataset_names)} 个严标准文件名。")

    # 3. 分组并提取
    os.makedirs(TARGET_DIR, exist_ok=True)
    success_count = 0
    missing_list = []
    
    # 按照纯净版名字进行分组归类
    groups = {}
    for name in dataset_names:
        match = re.search(r'(.*)(_table_\d+|_texture_\d+|_distort_\d+)$', name, re.IGNORECASE)
        pure_name = match.group(1) if match else name
        
        if pure_name not in groups:
            groups[pure_name] = set()
        groups[pure_name].add(name)

    print("\n🚚 正在严格比对并打包文件...")
    for pure_name, perturbed_names in groups.items():
        # 为每个核心场景单独建个子文件夹
        scene_dir = os.path.join(TARGET_DIR, pure_name)
        os.makedirs(scene_dir, exist_ok=True)
        
        # 3.1 提取【纯净版】
        if pure_name in available_bddls:
            shutil.copy2(available_bddls[pure_name], os.path.join(scene_dir, f"{pure_name}.bddl"))
            success_count += 1
        else:
            missing_list.append(f"{pure_name}.bddl (纯净版)")

        # 3.2 严格提取【同名扰动版】
        for p_name in perturbed_names:
            if p_name == pure_name: 
                continue # 纯净版上面提过了，跳过
                
            if p_name in available_bddls:
                shutil.copy2(available_bddls[p_name], os.path.join(scene_dir, f"{p_name}.bddl"))
                success_count += 1
            else:
                missing_list.append(f"{p_name}.bddl (扰动版)")

    # 4. 打印报告
    print("\n" + "="*50)
    print(f"✨ 提取完成！")
    print(f"🎉 成功精准拷贝了 {success_count} 个 BDDL 文件至:\n{TARGET_DIR}")
    
    if missing_list:
        print(f"\n⚠️ 提醒：有 {len(missing_list)} 个 BDDL 没有找到 (这说明你的 BDDL 库里并没有生成对应名字的文件):")
        for m in missing_list[:10]:
            print(f"  - {m}")
        if len(missing_list) > 10:
            print("  ... 等等")
    print("="*50)

if __name__ == "__main__":
    main()