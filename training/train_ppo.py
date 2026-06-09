#!/usr/bin/env python
# -*- coding:utf-8 -*-

import sys
import os
import logging
import re
import glob

# ==============================================================
# 1. 全局日志拦截与静音配置
# ==============================================================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

class DeprecatedLogFilter(logging.Filter):
    def filter(self, record):
        if "Flax classes are deprecated" in record.getMessage():
            return False
        return True

logging.getLogger().addFilter(DeprecatedLogFilter())
for name in logging.root.manager.loggerDict:
    logging.getLogger(name).addFilter(DeprecatedLogFilter())

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ==============================================================
# 2. 核心依赖载入与静态环境注册
# ==============================================================
import transformers.modeling_utils
import transformers.integrations.peft

transformers.modeling_utils.maybe_load_adapters = lambda *args, **kwargs: (None, None, {})
transformers.integrations.peft.maybe_load_adapters = lambda *args, **kwargs: (None, None, {})

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path: sys.path.append(ROOT_DIR)
if CURRENT_DIR not in sys.path: sys.path.append(CURRENT_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import yaml
import json
from datasets import Dataset
from torch.utils.data import DataLoader

from transformers import AutoProcessor, CLIPTokenizer, CLIPTextModel, CLIPTextConfig
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model, TaskType  

from test_full_pipeline import Text2VisualBridge 
# 🌟 确保这里是你正确的 API 文件名（有数字 1）
from restolation_api1 import RestorationAPI       

# ==============================================================
# 3. 基础设施组件定义 (DINO 与 奖励判别模型)
# ==============================================================
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.projection = nn.Sequential(
            nn.Conv2d(2304, 512, kernel_size=3, padding=1), 
            nn.GroupNorm(8, 512), 
            nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1), 
            nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )
        
    def forward(self, x_orig, x_dist):
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear', align_corners=False)
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear', align_corners=False)
        layers_o = self.backbone.get_intermediate_layers(x_o, n=5)
        layers_d = self.backbone.get_intermediate_layers(x_d, n=5)
        def process_tensor(l): 
            return l.reshape(l.shape[0], 32, 32, -1).permute(0, 3, 1, 2).contiguous()
        f = torch.cat([process_tensor(layers_o[i]) for i in [4, 2, 0]] + 
                      [process_tensor(layers_d[i]) for i in [4, 2, 0]], dim=1)
        return self.projection(f)

class RewardModel(nn.Module):
    def __init__(self, text_encoder, device):
        super().__init__()
        self.device = device
        self.text_encoder = text_encoder
        self.visual_encoder = AppearanceEncoderDINO(texture_dim=6).to(device).eval()
        self.vis_projector = nn.Linear(6, 128).to(device)
        self.txt_projector = nn.Linear(768, 128).to(device)
        self.score_head = nn.Sequential(
            nn.Linear(257, 64), nn.GELU(), nn.Linear(64, 1)
        ).to(device)

    def forward(self, img_repaired, img_orig, img_dist, prompt_ids):
        img_repaired = img_repaired.to(self.device)
        img_orig = img_orig.to(self.device)
        img_dist = img_dist.to(self.device)
        prompt_ids = prompt_ids.to(self.device)
        
        with torch.no_grad():
            z_map_rep = self.visual_encoder(img_repaired, img_dist)
            z_map_orig = self.visual_encoder(img_orig, img_dist)
            txt_raw = self.text_encoder(prompt_ids).pooler_output.detach().float()
            
        vis_feat = F.normalize(self.vis_projector(z_map_rep.mean(dim=(2, 3))), dim=-1)
        txt_feat = F.normalize(self.txt_projector(txt_raw), dim=-1)
        
        # 🌟 优化：拉大优质样本和劣质样本的余弦相似度差距
        cos_sim = F.cosine_similarity(z_map_rep.view(z_map_rep.size(0), -1), z_map_orig.view(z_map_orig.size(0), -1), dim=-1)
        fid = torch.exp(cos_sim * 2.0).unsqueeze(-1) # 指数放大
        
        combined = torch.cat([vis_feat, txt_feat, fid], dim=-1)
        return self.score_head(combined)

# ==============================================================
# 4. 强化学习策略网络拓扑封装
# ==============================================================
class Qwen2VLWithValueHead(nn.Module):
    def __init__(self, model_path, device, force_cpu=False):
        super().__init__()
        from transformers import Qwen2VLForConditionalGeneration, AutoConfig
        
        base_model_path = "/data/wyt/vla_rl_train/models/qwen/Qwen2-VL-7B-Instruct"
        config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True, local_files_only=True)
        self.actor = Qwen2VLForConditionalGeneration(config)
        
        abs_path = os.path.abspath(model_path)
        weight_files = sorted(glob.glob(os.path.join(abs_path, "*.safetensors")))
        for f_path in weight_files:
            state_dict = load_file(f_path, device="cpu") 
            self.actor.load_state_dict(state_dict, strict=False)
            
        self.target_device = "cpu" if force_cpu else device
        self.actor.to(self.target_device).to(torch.bfloat16)
        
        if not force_cpu:
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=8,                           
                lora_alpha=16,                 
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  
            )
            self.actor = get_peft_model(self.actor, peft_config)
            self.actor.gradient_checkpointing_enable()
        
        self.hidden_size = 3584 
        self.value_head = nn.Linear(self.hidden_size, 1).to(self.target_device).to(torch.bfloat16)
        
    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw=None, mm_token_type_ids=None):
        input_ids = input_ids.to(self.target_device)
        attention_mask = attention_mask.to(self.target_device)
        if pixel_values is not None: pixel_values = pixel_values.to(self.target_device)
        if image_grid_thw is not None: image_grid_thw = image_grid_thw.to(self.target_device)
        if mm_token_type_ids is not None: mm_token_type_ids = mm_token_type_ids.to(self.target_device)

        outputs = self.actor(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,  
            output_hidden_states=True
        )
        h_states = outputs.hidden_states if hasattr(outputs, "hidden_states") else outputs.base_model_output.hidden_states
        last_hidden_state = h_states[-1]
        values = self.value_head(last_hidden_state.mean(dim=1).to(torch.bfloat16))
        return outputs.logits, values

def load_dataset_for_ppo(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    queries, npz_paths, raw_img_paths = [], [], [] 
    DATASET_BASE_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    IMAGE_BASE_DIR = "/data/wyt/vla_rl_train/data/sft_images/" 
    for item in data:
        queries.append(item.get("instruction", "Describe texture distortions and provide restoration prompt."))
        file_name = item.get("file_name", "") or os.path.basename(item["image_path"]).replace(".png", ".npz")
        npz_paths.append(os.path.join(DATASET_BASE_DIR, file_name))
        raw_img_paths.append(os.path.join(IMAGE_BASE_DIR, file_name.replace(".npz", ".png")))
    return Dataset.from_dict({"query": queries, "npz_path": npz_paths, "image_path": raw_img_paths})

# ==============================================================
# 5. 主训练节点执行流
# ==============================================================
def train_ppo_pure():
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(CURRENT_DIR)
    config_path = os.path.join(ROOT_DIR, "config/config.yaml")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    TARGET_DEVICE = "cuda:3"  
    torch.cuda.set_device(TARGET_DEVICE)

    QWEN_MERGED_PATH = "/data/wyt/vla_rl_train/models/policy_sft_model"
    model = Qwen2VLWithValueHead(QWEN_MERGED_PATH, device=TARGET_DEVICE)
    
    print("[Pipeline] Instantiating Reference Model on SYSTEM CPU MEMORY...")
    ref_model = Qwen2VLWithValueHead(QWEN_MERGED_PATH, device=TARGET_DEVICE, force_cpu=True)
    ref_model.eval()
    for p in ref_model.parameters(): p.requires_grad = False
        
    BASE_MODEL_PATH = "/data/wyt/vla_rl_train/models/qwen/Qwen2-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True, local_files_only=True)
    tokenizer = processor.tokenizer

    LOCAL_TOKENIZER_PATH = "/data/wyt/vla_rl_train/models/sdxl_components/tokenizer"
    LOCAL_ENCODER_PATH = "/data/wyt/vla_rl_train/models/sdxl_components/text_encoder"
    clip_tokenizer = CLIPTokenizer(vocab_file=os.path.join(LOCAL_TOKENIZER_PATH, "vocab.json"), merges_file=os.path.join(LOCAL_TOKENIZER_PATH, "merges.txt"))
    with open(os.path.join(LOCAL_ENCODER_PATH, "config.json"), 'r', encoding='utf-8') as f:
        clip_config = CLIPTextConfig.from_dict(json.load(f))
    clip_encoder = CLIPTextModel(clip_config).to(TARGET_DEVICE)
    clip_encoder.load_state_dict(load_file(os.path.join(LOCAL_ENCODER_PATH, "model.safetensors"), device="cpu"), strict=False)
    clip_encoder.eval()

    reward_model = RewardModel(text_encoder=clip_encoder, device=TARGET_DEVICE)
    reward_model.eval()

    text_bridge = Text2VisualBridge().to(TARGET_DEVICE).eval()
    text_bridge.load_state_dict(torch.load(os.path.join(ROOT_DIR, "training/checkpoints_vla_v5/text_bridge_final.pth"), map_location="cpu"))
    
    # 自动挂载最新的带有时间戳的 Restoration API
    api_run_dirs = glob.glob(os.path.join(ROOT_DIR, "training/run_*_checkpoints"))
    if not api_run_dirs:
        raise FileNotFoundError("❌ 未找到 Restoration API 的权重文件夹")
    
    LATEST_API_DIR = max(api_run_dirs, key=os.path.getmtime)
    weight_files = glob.glob(os.path.join(LATEST_API_DIR, "encoder_ult_ep*.pth"))
    LATEST_API_EPOCH = max(int(re.search(r'ep(\d+)\.pth', f).group(1)) for f in weight_files)

    print(f"\n[API Initialize] 成功挂载自动重修修复引擎: {LATEST_API_DIR} (Epoch {LATEST_API_EPOCH})")
    
    api = RestorationAPI(
        device=TARGET_DEVICE,
        sdxl_path="/data/wyt-stream/stable-diffusion-xl-base-1.0",
        controlnet_path="/data/wyt-stream/controlnet-canny-sdxl-1.0",
        weights_dir=LATEST_API_DIR,
        epoch=LATEST_API_EPOCH
    )

    RAW_JSON_PATH = os.path.join(ROOT_DIR, config["data"]["raw_json"])
    dataset = load_dataset_for_ppo(RAW_JSON_PATH)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True) 

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    
    CLIP_EPSILON = 0.2
    PPO_EPOCHS = config["training"]["reward"].get("epochs", 5)
    GRADIENT_ACCUMULATION_STEPS = 8

    print(f"\n[System] Pure LoRA Lightweight Optimizer Pipeline Activated on {TARGET_DEVICE}.\n")

    for epoch in range(PPO_EPOCHS):
        optimizer.zero_grad() 
        for step, batch_data in enumerate(dataloader):
            inst = batch_data["query"][0]
            img_path = batch_data["image_path"][0]
            npz_path = batch_data["npz_path"][0]
            if not os.path.exists(img_path) or not os.path.exists(npz_path): continue

            # --- 阶段 1: 动作推理 ---
            messages = [{"role": "user", "content": [{"type": "image", "image": img_path}, {"type": "text", "text": inst}]}]
            text_template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            from qwen_vl_utils import process_vision_info
            image_inputs, _ = process_vision_info(messages)
            
            inputs = processor(
                text=[text_template], 
                images=image_inputs, 
                padding=True, 
                return_tensors="pt",
                resized_heights=[448],
                resized_widths=[448]
            ).to(TARGET_DEVICE)

            model.eval()
            with torch.no_grad():
                # 🚀 提速优化 1：压缩 Qwen 生成的最大长度
                generated_ids = model.actor.generate(**inputs, max_new_tokens=15, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            
            input_len = inputs.input_ids.shape[1]
            action_tokens = generated_ids[:, input_len:]
            action_prompt = tokenizer.decode(action_tokens[0], skip_special_tokens=True)

            # --- 阶段 2: 环境演进 ---
            env_data = np.load(npz_path)
            clip_inputs = clip_tokenizer(action_prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(TARGET_DEVICE)
            
            with torch.no_grad():
                text_embed = clip_encoder(clip_inputs.input_ids).pooler_output.float()
                z_map = text_bridge(text_embed)
                torch.cuda.set_device(TARGET_DEVICE)
                torch.cuda.empty_cache() 
                
                # 🚀 提速优化 2：降低 SDXL 步数和重试门槛
                restored_img_np, api_score = api(
                    z_map=z_map, 
                    img_dist_np=env_data['obs_dist'].astype(np.uint8), 
                    mask_np=env_data['table_mask'].astype(np.uint8),
                    num_inference_steps=15,  
                    max_retries=1,           
                    threshold=30.0          
                )

            def to_tensor_env(img_np):
                return torch.from_numpy(img_np).float().permute(2, 0, 1).unsqueeze(0).to(TARGET_DEVICE) / 127.5 - 1.0

            with torch.no_grad():
                reward_score = reward_model(to_tensor_env(restored_img_np), to_tensor_env(env_data['obs_base']), to_tensor_env(env_data['obs_dist']), clip_inputs.input_ids)
            
            # 🌟 收敛优化：暴力放大 Reward，强迫 Qwen 产生可观的梯度！
            reward = reward_score.squeeze().float() * 100.0

            # --- 阶段 3: 优化对齐 ---
            model.train()
            full_input_ids = torch.cat([inputs.input_ids, action_tokens], dim=1)
            
            if "mm_token_type_ids" in inputs and inputs.mm_token_type_ids is not None:
                action_mm_types = torch.zeros_like(action_tokens).to(TARGET_DEVICE)
                full_mm_token_type_ids = torch.cat([inputs.mm_token_type_ids, action_mm_types], dim=1)
            else:
                full_mm_token_type_ids = None
            
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, values = model(
                    input_ids=full_input_ids, attention_mask=torch.ones_like(full_input_ids),
                    pixel_values=inputs.get("pixel_values", None), image_grid_thw=inputs.get("image_grid_thw", None),
                    mm_token_type_ids=full_mm_token_type_ids
                )
                
                with torch.no_grad():
                    ref_logits, _ = ref_model(
                        input_ids=full_input_ids.cpu(), 
                        attention_mask=torch.ones_like(full_input_ids).cpu(),
                        pixel_values=inputs.get("pixel_values", None).cpu() if inputs.get("pixel_values", None) is not None else None, 
                        image_grid_thw=inputs.get("image_grid_thw", None).cpu() if inputs.get("image_grid_thw", None) is not None else None,
                        mm_token_type_ids=full_mm_token_type_ids.cpu() if full_mm_token_type_ids is not None else None
                    )

                action_logits = logits[:, input_len-1:-1, :]
                action_log_probs = F.log_softmax(action_logits, dim=-1).gather(dim=-1, index=action_tokens.unsqueeze(-1)).squeeze(-1)
                
                ref_action_logits = ref_logits[:, input_len-1:-1, :].to(TARGET_DEVICE) 
                ref_log_probs = F.log_softmax(ref_action_logits, dim=-1).gather(dim=-1, index=action_tokens.unsqueeze(-1)).squeeze(-1)

                reward_bf16 = reward.to(torch.bfloat16)  
                advantage = reward_bf16 - values.squeeze()
                
                log_ratio = action_log_probs.mean(dim=-1) - ref_log_probs.mean(dim=-1)
                log_ratio = torch.clamp(log_ratio, min=-10.0, max=10.0)
                ratio = torch.exp(log_ratio)
                
                surr1 = ratio * advantage.detach()
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * advantage.detach()
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values.squeeze(), reward_bf16.detach())  
                
                total_loss = (policy_loss + 0.5 * value_loss) / GRADIENT_ACCUMULATION_STEPS

            del logits, ref_logits, action_log_probs, ref_log_probs, ratio, surr1, surr2, advantage
            torch.cuda.empty_cache()

            total_loss.backward()  

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=1.0) 
                optimizer.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()

            if step % 5 == 0:
                print(f"[Epoch {epoch+1}] Step {step} | Reward(x100): {reward.item():.4f} | API Score: {api_score:.1f} | Loss: {total_loss.item():.4f}")

        save_dir = f"/data/wyt/vla_rl_train/models/qwen2_vl_lora_ppo_epoch_{epoch+1}"
        print(f"[Save] Exporting LoRA adapter weights to: {save_dir}")
        model.actor.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)

if __name__ == "__main__":
    train_ppo_pure()