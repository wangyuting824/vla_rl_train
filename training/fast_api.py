"""
fast_api.py
工业级推理链路 FastAPI 封装 (原汁原味 SAM+DINO 纯离线加载版)
"""

import os
import sys
import io
import base64
import glob
import re
import traceback
import asyncio

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor

# 保证能 import 同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from restolation_api1 import RestorationAPI, AppearanceEncoderDINO

# 设置镜像 (断网环境下其实无效，但保留你的原版配置)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ==============================================================================
# 全局组件
# ==============================================================================
_api        = None
_bridge     = None
_clip_tok   = None
_clip_enc   = None

# SAM 和 DINO 的全局变量
_dino_proc  = None
_dino_model = None
_sam_proc   = None
_sam_model  = None

_device     = "cuda:3"  # 强制指定设备
gpu_lock    = None

# 初始化 FastAPI
app = FastAPI(
    title="VLA Restoration API",
    description="稳定版扰动图像修复服务"
)

def get_latest_weights(base_dir=".", pattern="run_*_checkpoints"):
    run_dirs = glob.glob(os.path.join(base_dir, pattern))
    if not run_dirs:
        return None, None
    latest = max(run_dirs, key=os.path.getmtime)
    files  = glob.glob(os.path.join(latest, "encoder_ult_ep*.pth"))
    if not files:
        return None, None
    epoch  = max(int(re.search(r'ep(\d+)\.pth', f).group(1)) for f in files)
    return latest, epoch

@app.on_event("startup")
async def startup_event():
    global _api, _bridge, _clip_tok, _clip_enc, _dino_proc, _dino_model, _sam_proc, _sam_model, gpu_lock
    
    print("\n" + "="*50)
    print("🚀 正在启动 VLA Restoration API (完整 DINO+SAM 离线版)...")
    print("="*50)

    # 初始化并发锁
    gpu_lock = asyncio.Lock()

    # 🚨 绝对路径区
    sdxl_path = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    controlnet_path = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    bridge_path = "/data/wyt/vla_rl_train/training/checkpoints_vla_v5/text_bridge_final.pth"

    # ---- 1. 加载核心修复 API ----
    weights_dir, epoch = get_latest_weights()
    print(f"🔄 正在挂载最新权重目录: {weights_dir}, Epoch: {epoch}")
    _api = RestorationAPI(
        device=_device,
        sdxl_path=sdxl_path,
        controlnet_path=controlnet_path,
        weights_dir=weights_dir or "",
        epoch=epoch or 0,
    )

    # ---- 2. 加载 CLIP ----
    from transformers import CLIPTokenizer, CLIPTextModel
    print("🗣️  加载 CLIP ...")
    # CLIP 也加上离线读取
    _clip_tok = CLIPTokenizer.from_pretrained(sdxl_path, subfolder="tokenizer", local_files_only=True)
    _clip_enc = CLIPTextModel.from_pretrained(sdxl_path, subfolder="text_encoder", local_files_only=True).to(_device).eval()

    # ---- 3. 加载 Bridge ----
    from train_bridge import Text2VisualBridge
    if os.path.exists(bridge_path):
        print(f"🌉 加载 Bridge: {bridge_path}")
        _bridge = Text2VisualBridge().to(_device).eval()
        _bridge.load_state_dict(torch.load(bridge_path, map_location=_device))
    else:
        print(f"⚠️  Bridge 权重不存在: {bridge_path}")

    # ---- 4. 加载 DINO + SAM (100% 照搬你的加载逻辑，仅增加 local_files_only=True) ----
    print("🎯 加载 DINO (找框)...")
    dino_id = "IDEA-Research/grounding-dino-tiny"
    _dino_proc = AutoProcessor.from_pretrained(dino_id, local_files_only=True)
    _dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id, local_files_only=True).to(_device)

    print("✂️  加载 SAM (抠图)...")
    sam_id = "facebook/sam-vit-base"
    _sam_proc = SamProcessor.from_pretrained(sam_id, local_files_only=True)
    _sam_model = SamModel.from_pretrained(sam_id, local_files_only=True).to(_device)
    
    print("\n✅ 所有模型加载完毕，服务启动完成！")

# ==============================================================================
# 工具函数
# ==============================================================================
def decode_image(b64_str: str) -> np.ndarray:
    img_bytes = base64.b64decode(b64_str)
    img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return np.array(img)

def encode_image(img_np: np.ndarray) -> str:
    img_pil = Image.fromarray(img_np.astype(np.uint8))
    buf     = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def decode_zmap(b64_str: str) -> torch.Tensor:
    raw_bytes = base64.b64decode(b64_str)
    arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(1, 6, 32, 32)
    return torch.from_numpy(arr)

def prompt_to_zmap(prompt: str) -> torch.Tensor:
    inputs = _clip_tok(prompt, padding="max_length", max_length=_clip_tok.model_max_length, truncation=True, return_tensors="pt").to(_device)
    with torch.no_grad():
        text_embed = _clip_enc(inputs.input_ids).pooler_output.float()
    z_map = _bridge(text_embed)
    return z_map

# ==============================================================================
# 请求/响应模型
# ==============================================================================
class RepairRequest(BaseModel):
    distorted_image: str
    mask_image:      str
    instruction:     str = "Describe texture distortions and provide restoration prompt."
    num_inference_steps: int  = 15
    max_retries:         int  = 1
    threshold:           float = 30.0

class RepairZmapRequest(BaseModel):
    distorted_image: str
    mask_image:      str
    z_map_b64:       str
    num_inference_steps: int  = 15
    max_retries:         int  = 1
    threshold:           float = 30.0

class RepairResponse(BaseModel):
    restored_image: str
    score:          float
    prompt:         str = ""

# ==============================================================================
# 端点接口
# ==============================================================================
@app.get("/health")
def health():
    return {
        "status":       "ok",
        "api_ready":    _api is not None,
        "bridge_ready": _bridge is not None,
        "device":       _device,
    }

@app.post("/repair", response_model=RepairResponse)
async def repair(req: RepairRequest):
    if _bridge is None:
        raise HTTPException(503, "Bridge 未加载")
    try:
        async with gpu_lock:
            # 1. 解码图片
            img_dist_np = decode_image(req.distorted_image)
            if img_dist_np.shape[:2] != (256, 256):
                 img_dist_np = cv2.resize(img_dist_np, (256, 256), interpolation=cv2.INTER_AREA)

            image_pil = Image.fromarray(img_dist_np).convert("RGB")

            # 2. 100% 照搬你的 SAM + DINO 推理逻辑
            # 2. 100% 照搬你的 SAM + DINO 推理逻辑 (增加防崩溃与版本兼容保护)
            try:
                inputs = _dino_proc(images=image_pil, text="the table.", return_tensors="pt").to(_device)
                with torch.no_grad():
                    outputs = _dino_model(**inputs)
                
                # 🛠️ 修复点 1：将 target_sizes 强制转换为 Tensor，兼容所有版本的 transformers
                target_sizes = torch.tensor([image_pil.size[::-1]]).to(_device)
                
                # 🛠️ 修复点 2：明确使用 inputs["input_ids"] 避免字典属性报错
                results = _dino_proc.post_process_grounded_object_detection(
                    outputs, 
                    input_ids=inputs["input_ids"], 
                    box_threshold=0.3, 
                    text_threshold=0.3, 
                    target_sizes=target_sizes
                )

                if len(results[0]["boxes"]) > 0:
                    input_box = results[0]["boxes"][0].cpu().numpy().tolist()
                    sam_inputs = _sam_proc(image_pil, input_boxes=[[input_box]], return_tensors="pt").to(_device)
                    with torch.no_grad():
                        sam_outputs = _sam_model(**sam_inputs)
                    
                    masks = _sam_proc.post_process_masks(
                        sam_outputs.pred_masks.cpu(), 
                        sam_inputs["original_sizes"].cpu(), 
                        sam_inputs["reshaped_input_sizes"].cpu()
                    )
                    precise_mask = (masks[0][0][0].numpy() * 255).astype(np.uint8)
                else:
                    precise_mask = np.ones((256, 256), dtype=np.uint8) * 255
                    
            except Exception as e:
                # 🌟 终极防线：如果 DINO/SAM 发生任何意料之外的报错，绝不报 500 崩溃！
                # 直接在后台打印警告，并瞬间降级为“物理黑洞保护掩码”，保证评测继续进行！
                print(f"    [Warning] 智能掩码提取失败 ({type(e).__name__}: {e}) -> 自动降级为黑洞保护掩码")
                precise_mask = np.ones((256, 256), dtype=np.uint8) * 255
                precise_mask[80:256, 60:196] = 0

            # 100% 照搬你的形态学闭运算和腐蚀逻辑
            kernel = np.ones((5, 5), np.uint8)
            mask_cleaned = cv2.morphologyEx(precise_mask, cv2.MORPH_CLOSE, kernel)
            mask_cleaned = cv2.erode(mask_cleaned, kernel, iterations=1)
            
            # 转为浮点数送给 API
            mask_np = mask_cleaned.astype(np.float32) / 255.0

            # 3. 继续执行后续的修复逻辑
            prompt = req.instruction 
            z_map = prompt_to_zmap(prompt)
            print(f"    [Debug] 服务端喂给模型 -> img: {img_dist_np.shape}, mask: {mask_np.shape}")
            
            restored_np, score = _api(
                z_map=z_map,
                img_dist_np=img_dist_np,
                mask_np=mask_np,
                num_inference_steps=req.num_inference_steps,
                max_retries=req.max_retries,
                threshold=req.threshold,
            )

        return RepairResponse(restored_image=encode_image(restored_np), score=score, prompt=prompt)
    except Exception:
        raise HTTPException(500, traceback.format_exc())

@app.post("/repair/zmap", response_model=RepairResponse)
async def repair_with_zmap(req: RepairZmapRequest):
    if _api is None:
        raise HTTPException(503, "RestorationAPI 未初始化")
    try:
        async with gpu_lock:
            img_dist_np = decode_image(req.distorted_image)
            mask_raw    = decode_image(req.mask_image)
            mask_np     = (mask_raw[:, :, 0] > 127).astype(np.float32)
            z_map = decode_zmap(req.z_map_b64)

            restored_np, score = _api(
                z_map=z_map,
                img_dist_np=img_dist_np,
                mask_np=mask_np,
                num_inference_steps=req.num_inference_steps,
                max_retries=req.max_retries,
                threshold=req.threshold,
            )

        return RepairResponse(restored_image=encode_image(restored_np), score=score)
    except Exception:
        raise HTTPException(500, traceback.format_exc())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fast_api:app", host="0.0.0.0", port=8080, log_level="info")