import os
import json
import base64
import numpy as np
import cv2
from io import BytesIO
from PIL import Image
from tqdm import tqdm
from zhipuai import ZhipuAI

# ================= 配置区 =================
# 1. 你的智谱 API Key (免费注册获取: https://open.bigmodel.cn/)
API_KEY = "7f1525a01e254a8792976831cb361a16.c5Tsv3g0ECp3jn4o"
# 2. 你的 npz 文件夹路径
NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
# 3. 生成的 JSON 保存路径
OUTPUT_JSON = "../data/raw_data.json"
# ==========================================

client = ZhipuAI(api_key=API_KEY)

def image_to_base64(img_array):
    """将 numpy 图像数组转换为 API 所需的 base64 字符串"""
    # 确保图像在 0-255 范围内，并且是 uint8 类型
    if img_array.max() <= 1.0:
        img_array = (img_array * 255).astype(np.uint8)
    
    img = Image.fromarray(img_array)
    buffered = BytesIO()
    # 压缩一下，防止超过 API 大小限制
    img.save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

def generate_prompts(dist_b64, base_b64):
    """调用 GLM-4V 生成 chosen 和 rejected 提示词 (纯英文)"""
    
    # 强制大模型扮演专家，并全英文输出 Prompt
    system_prompt = """You are an expert in robotic visual repair. I will provide you with two images:
Image 1: 【Original Clean Image】 (The perfect target state without any distortion).
Image 2: 【Distorted Image】 (The input state with noise, color blocks, or altered textures).

Please observe the differences carefully. Your task is to generate two text prompts IN ENGLISH that will guide an AI image repair model (like SDXL) to restore Image 2 back into Image 1.

1. chosen: A highly detailed, professional, and accurate prompt IN ENGLISH describing exactly what needs to be fixed. Focus on restoring specific textures (e.g., wood grain), correcting lighting, and removing specific artifacts (e.g., "remove blue color blocks", "restore brown wooden texture").
2. rejected: A vague, brief, or misleading prompt IN ENGLISH (e.g., just "fix the table", "repair image", or describing the wrong colors).

Strictly return the result in the following JSON format without any markdown tags or extra text:
{
    "chosen": "your detailed chosen prompt in English",
    "rejected": "your rejected prompt in English"
}
"""

    try:
        response = client.chat.completions.create(
            model="glm-4v-plus", 
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        # 严格按照你的顺序：第一张是原始图 (base_b64)，第二张是扰动图 (dist_b64)
                        {"type": "text", "text": "Image 1 (原始完美图像):"},
                        {"type": "image_url", "image_url": {"url": base_b64}},
                        {"type": "text", "text": "Image 2 (扰动受损图像):"},
                        {"type": "image_url", "image_url": {"url": dist_b64}}
                    ]
                }
            ],
            temperature=0.7,
            response_format={"type": "json_object"} 
        )
        
        result_str = response.choices[0].message.content
        return json.loads(result_str)
        
    except Exception as e:
        print(f"API 调用失败: {e}")
        return None
def main():
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    
    npz_files = [f for f in os.listdir(NPZ_DIR) if f.endswith('.npz')]
    print(f"📁 找到 {len(npz_files)} 个数据文件。开始生成 Prompt...")
    
    dataset = []
    
    for filename in tqdm(npz_files):
        filepath = os.path.join(NPZ_DIR, filename)
        try:
            data = np.load(filepath)
            
            # 读取图像并转换颜色通道 (根据你的 npz 格式可能是 BGR)
            dist_np = data['obs_dist']
            base_np = data['obs_base']
            
            # 如果你的数据保存时是 RGB，就不需要下面这两行；如果是 BGR，则取消注释
            # dist_np = cv2.cvtColor(dist_np, cv2.COLOR_BGR2RGB)
            # base_np = cv2.cvtColor(base_np, cv2.COLOR_BGR2RGB)
            
            dist_b64 = image_to_base64(dist_np)
            base_b64 = image_to_base64(base_np)
            
            # 调用 API
            prompts = generate_prompts(dist_b64, base_b64)
            
            if prompts:
                dataset.append({
                    "image_path": filepath,  # 保存原始数据路径
                    "chosen": prompts.get("chosen", ""),
                    "rejected": prompts.get("rejected", ""),
                    "instruction": "修复桌面环境以便机械臂抓取" # 全局固定指令
                })
                
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")
            continue

    # 保存结果
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
        
    print(f"\n✅ 数据集生成完毕！共 {len(dataset)} 条记录。已保存至: {OUTPUT_JSON}")

if __name__ == "__main__":
    main()