import json
import os
import torch
import time
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW 
from transformers import AutoTokenizer, OPTForCausalLM, get_scheduler
from tqdm import tqdm

# ================= 1. 路径与环境配置 (根据你的截图适配) =================
# 指向包含 viewpoint_alignment_xxx 的父目录
TRIPLET_ROOT = Path("/data/wyt/vla_rl_train/data/rl_triplet_dataset")
# 基础模型路径
LOCAL_MODEL_PATH = "/data/wyt/models/blip2-opt-2.7b"

# 自动生成带时间戳的输出文件夹
timestamp = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = f"/data/wyt/vla_rl_train/models/policy_sft_{timestamp}"

# 强制开启离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def get_latest_train_data(root_path):
    """自动寻找最新的视角对齐数据集"""
    subdirs = [d for d in root_path.iterdir() if d.is_dir() and d.name.startswith("viewpoint_alignment_")]
    if not subdirs:
        print(f"❌ 错误：在 {root_path} 下没找到任何 viewpoint_alignment 文件夹")
        return None
    
    # 按照目录名排序，取最新的一个
    latest_dir = max(subdirs, key=lambda d: d.name)
    # 匹配你截图中的文件名
    json_path = latest_dir / "train_viewpoint_with_captions.json"
    
    if json_path.exists():
        print(f"✅ 成功定位训练数据: {json_path}")
        return json_path
    else:
        print(f"❌ 错误：在目录 {latest_dir} 中未找到 train_viewpoint_with_captions.json")
        return None

# ================= 2. 训练超参数 =================
BATCH_SIZE = 1      # 显存够大的话可以尝试 2 或 4，目前建议 1 以防 OOM
EPOCHS = 3          # 1000 条数据建议跑 3-5 轮
LEARNING_RATE = 2e-6 # 极低学习率，保护大模型权重
MAX_LENGTH = 320    # 包含描述和 Prompt 的最大长度
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= 3. 数据集加载类 =================
class PolicySFTDataset(Dataset):
    def __init__(self, json_path, tokenizer, max_length):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 严格按照推理模板拼接：Image: {描述}\nInstruction: {任务}\nRepair Prompt: {答案}
        query_text = f"Image: {item['image_caption']}\nInstruction: {item['instruction']}\nRepair Prompt:"
        answer_text = f" {item['chosen_prompt']}{self.tokenizer.eos_token}"
        
        # 编码。Query 部分不计算 Loss，答案部分计算 Loss
        query_ids = self.tokenizer.encode(query_text, add_special_tokens=True) 
        answer_ids = self.tokenizer.encode(answer_text, add_special_tokens=False)
        
        input_ids = query_ids + answer_ids
        # Label 逻辑：输入部分设为 -100 (被 Loss 忽略)，答案部分保留
        labels = [-100] * len(query_ids) + answer_ids
        
        # 填充
        padding_len = self.max_length - len(input_ids)
        if padding_len > 0:
            input_ids += [self.tokenizer.pad_token_id] * padding_len
            labels += [-100] * padding_len
        else:
            input_ids = input_ids[:self.max_length]
            labels = labels[:self.max_length]
            
        return {
            'input_ids': torch.tensor(input_ids),
            'attention_mask': torch.tensor([1 if x != self.tokenizer.pad_token_id else 0 for x in input_ids]),
            'labels': torch.tensor(labels)
        }

# ================= 4. 训练主逻辑 =================
def run_sft_training():
    # 1. 获取数据路径
    json_path = get_latest_train_data(TRIPLET_ROOT)
    if not json_path: return

    # 2. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. 加载模型 (FP32 全精度，防止 nan 爆炸)
    print(f"📦 正在加载预训练模型...")
    model = OPTForCausalLM.from_pretrained(
        LOCAL_MODEL_PATH, 
        local_files_only=True, 
        torch_dtype=torch.float32, 
        low_cpu_mem_usage=True,
        device_map="auto"
    )

    # 4. 准备 Dataloader
    dataset = PolicySFTDataset(json_path, tokenizer, MAX_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 5. 设置优化器与调度器
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, eps=1e-8)
    num_steps = len(dataloader) * EPOCHS
    scheduler = get_scheduler("linear", optimizer, 0, num_steps)

    print(f"🚀 开始微调，目标模型目录: {OUTPUT_DIR}")
    
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            optimizer.zero_grad()
            
            # 将数据移动到对应设备
            inputs = {k: v.to(model.device) for k, v in batch.items()}
            
            outputs = model(**inputs)
            loss = outputs.loss
            
            if torch.isnan(loss):
                print("⚠️ 警告：检测到 NaN Loss，已跳过本次更新")
                continue

            loss.backward()
            # 梯度裁剪，保持模型稳定性
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        print(f"📊 Epoch {epoch+1} 结束，平均 Loss: {total_loss/len(dataloader):.4f}")

    # 6. 保存训练好的策略模型
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✨ 训练圆满完成！模型已存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_sft_training()