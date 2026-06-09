import torch
import os
from transformers import AutoTokenizer, OPTForCausalLM

# ================= 1. 环境与路径配置 =================
# 强制开启离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 指向你微调后保存模型的目录
MODEL_PATH = "/data/wyt/vla_rl_train/models/policy_sft_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def run_inference():
    # 清理显存碎片，防止之前的报错残留
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"📦 正在从 {MODEL_PATH} 加载模型...")
    
    try:
        # 1. 加载 Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        
        # 2. 加载模型 (使用 FP16 减少显存压力)
        # 注意：这里直接使用 OPTForCausalLM，对应你的 config.json
        model = OPTForCausalLM.from_pretrained(
            MODEL_PATH, 
            local_files_only=True,
            torch_dtype=torch.float16, 
            low_cpu_mem_usage=True
        ).to(DEVICE)
        
        model.eval()
        
        print(f"✅ 模型加载成功！")
        print(f"🔍 Pad Token ID: {tokenizer.pad_token_id}")
        print(f"🔍 EOS Token ID: {tokenizer.eos_token_id}")

    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # 3. 准备测试案例 (模拟你数据集中的场景)
    test_cases = [
        {
            "caption": "The lighting is very dim, the robotic arm is blurry in the dark shadow.",
            "instruction": "Pick up the blue object from the table."
        },
        {
            "caption": "There is a strong reflection on the surface, making the block look white.",
            "instruction": "Place the block into the green bowl."
        }
    ]

    print("\n🚀 开始生成测试 (Greedy Search 模式)：\n" + "="*60)

    for i, case in enumerate(test_cases):
        # 必须严格遵守训练时的模板格式
        prompt = (
            f"Image: {case['caption']}\n"
            f"Instruction: {case['instruction']}\n"
            f"Repair Prompt:"
        )

        # 编码并移动到 GPU
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        # 4. 执行推理
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=48,      # 限制长度，防止模型复读机
                do_sample=False,        # 关键：设为 False 避免 CUDA 采样错误
                num_beams=1,            # 最简单的生成方式
                repetition_penalty=1.2, # 惩罚重复内容
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            )

        # 5. 解码输出
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # 提取结果（截断输入部分）
        if "Repair Prompt:" in full_text:
            generated_part = full_text.split("Repair Prompt:")[-1].strip()
        else:
            generated_part = full_text

        print(f"【案例 {i+1}】")
        print(f">> 视觉描述: {case['caption']}")
        print(f">> 原始任务: {case['instruction']}")
        print(f">> 模型预测: {generated_part}")
        print("-" * 60)

if __name__ == "__main__":
    run_inference()