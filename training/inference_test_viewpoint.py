import torch
import os
from transformers import AutoTokenizer, OPTForCausalLM

# ================= 1. 环境与路径配置 =================
os.environ["TRANSFORMERS_OFFLINE"] = "1"
MODEL_PATH = "/data/wyt/vla_rl_train/models/policy_sft_20260315_141348"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def run_vla_inference_v2():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"📦 正在加载策略模型: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    # 显式指定 FP16 推理
    model = OPTForCausalLM.from_pretrained(
        MODEL_PATH, 
        local_files_only=True,
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True
    ).to(DEVICE)
    model.eval()

    test_cases = [
        {
            "caption": "Professional robotics perspective, showing a tilted camera view of a soup can on the workspace.",
            "instruction": "Pick up the alphabet soup and place it in the basket."
        },
        {
            "caption": "The camera view is skewed to the left, robotic arm is off-center.",
            "instruction": "Move the black bowl to the green tray."
        }
    ]

    print("\n🚀 采用优化后的采样策略生成：")
    print("=" * 70)

    for i, case in enumerate(test_cases):
        prompt = f"Image: {case['caption']}\nInstruction: {case['instruction']}\nRepair Prompt:"
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=64,
                # --- 核心改动：不再使用贪婪搜索 ---
                do_sample=True,          # 开启随机采样
                temperature=0.6,         # 降低发散性，保持逻辑
                top_p=0.85,              # 仅从累计概率 85% 的词中选
                repetition_penalty=1.8,  # 极大提高重复惩罚，根治“复读机”
                no_repeat_ngram_size=3,  # 连续3个词不能重复出现
                # -----------------------------
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )

        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        generated_part = full_text.split("Repair Prompt:")[-1].strip()

        print(f"【测试案例 {i+1}】")
        print(f"🤖 任务: {case['instruction']}")
        print(f"✨ 修复指令: \033[92m{generated_part}\033[0m")
        print("-" * 70)

if __name__ == "__main__":
    run_vla_inference_v2()