import os
import torch
import numpy as np
import cv2
import random
from PIL import Image
from diffusers import (
    StableDiffusionXLControlNetImg2ImgPipeline, 
    ControlNetModel, 
    DPMSolverMultistepScheduler
)

# --- 1. 環境隔離 ---
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 鎖定 GPU 1
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

# --- 🌟 萬能 Canny 強效淨化函數 🌟 ---
def clean_and_enhance_canny_strong(canny_gray):
    """
    針對 SDXL 接收不連續、像素塊 Canny 導致幾何崩潰的問題，
    進行強效去噪、二值化、大尺寸 Dilation (膨脹)，
    強化連續、粗壯骨架的鎖定力，洗乾淨像素細節。
    """
    # 🌟 修改點 1：將 Canny 分辨率固定為 SDXL 推薦的 1024x1024
    # 確保在進行像素操作前，結構已具備足夠清晰度
    canny_resized = cv2.resize(canny_gray, (1024, 1024), interpolation=cv2.INTER_AREA)
    
    # 🌟 修改點 2：將二值化閾值大幅提高（原本是 50），洗掉噪點
    _, canny_binary = cv2.threshold(canny_resized, 150, 255, cv2.THRESH_BINARY)
    
    # 🌟 修改點 3：使用大尺寸的 Dilation (膨脹) Kernel 尺寸從 (3,3) 提升到 (7,7) 或 (9,9)
    # 並增加 iterations（重複次數）
    # 這會強制讓機械臂骨架變得更粗壯、更光滑，徹底融化掉不連續的像素塊。
    kernel = np.ones((7, 7), np.uint8) 
    canny_cleaned = cv2.dilate(canny_binary, kernel, iterations=1)
    
    # 將灰度 Canny 轉回 RGB PIL Image
    canny_enhanced_rgb = Image.fromarray(np.stack([canny_cleaned]*3, axis=-1))
    return canny_enhanced_rgb

def run_precision_repair_refined_v4():
    DEVICE = "cuda:0" 
    
    # --- 路徑配置 ---
    MODEL_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0"
    CONTROLNET_PATH = "/data/wyt-stream/controlnet-canny-sdxl-1.0"
    DATA_DIR = "/data/wyt/vla_rl_train/data/final_tex_dataset_pairs"

    print(f"⏳ 正在加載模型 (精度模式: Float32)...")
    try:
        # 使用 Float32 解決彩色馬賽克問題
        controlnet = ControlNetModel.from_pretrained(
            CONTROLNET_PATH, torch_dtype=torch.float32, local_files_only=True
        ).to(DEVICE)
        
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            MODEL_PATH, controlnet=controlnet, torch_dtype=torch.float32, 
            local_files_only=True, use_safetensors=True
        ).to(DEVICE)
        
        # 強制 VAE 在 float32 運行防止黑圖
        pipe.vae.to(dtype=torch.float32)
        
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++"
        )
        
        # A800 顯存夠大，不建議開啟 cpu_offload 以換取速度
        # pipe.enable_model_cpu_offload() 
        print("✅ 模型 Float32 v4 引擎就緒！")
    except Exception as e:
        print(f"❌ 加載失敗: {e}")
        return

    # --- 數據準備 ---
    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npz')]
    target_npz = random.choice(npz_files)
    print(f"📦 正在修復樣本: {target_npz}")

    data = np.load(os.path.join(DATA_DIR, target_npz))
    
    # distorted 圖 (OpenCV 格式)
    raw_distorted_np = data['distorted'] 
    dist_pil = Image.fromarray(cv2.cvtColor(raw_distorted_np, cv2.COLOR_BGR2RGB)).resize((1024, 1024))

    # 🌟 修改點 4：對讀取的 Canny 進行強效預處理清洗與膨脹
    print("🔥 正在進行 Canny 強效淨化與結構增強預處理...")
    cleaned_edge_pil = clean_and_enhance_canny_strong(data['canny'])
    
    # 將 distorted 也轉為 OpenCV 用於導向濾波
    guide_np = cv2.resize(raw_distorted_np, (1024, 1024))

    # 針對 VLA 仿真的 Prompt
    # 加入了 photorealistic 和 exact geometry（精確幾何），
    # 配合清洗後的 Canny，強行鎖定幾何形狀。
    prompt = "a photorealistic silver robotic arm on a clean white wooden desk, exact geometry, laboratory setting, industrial lighting, high refinement"
    # 負Prompt洗乾淨雜質和馬賽克
    negative_prompt = "colorful noise, outlines, blurry, deformed, distorted perspective, mosaic, white spots"

    print("🚀 執行精細推理 (帶有階梯介入和濾波修復)...")
    with torch.inference_mode():
        # 1.FP16 隱空間生成
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=dist_pil,               # 底色參考避免崩潰
            control_image=cleaned_edge_pil, # 🌟 修改點 5：使用清洗膨脹後的 Canny
            
            # 🌟 核心參數調整
            # 🌟 修改點 6： strength=0.45保留約一半原圖信息
            strength=0.45, 
            # 🌟 修改點 7：幾何約束從標準 1.2 降回 0.9。
            # 因為我們手動膨脹了 Canny，結構已經肥大，不需要太高約束，防止臃腫。
            controlnet_conditioning_scale=0.9, 
            
            # 引導係數保持高，強制執行Prompt
            guidance_scale=12.0,               
            num_inference_steps=35,            # FP32 下 35 步質量已足夠
            
            # 💡 模擬階梯式接入 (diffusers 原生支持屬性)
            control_guidance_start=0.2,   
            control_guidance_end=0.8,     
            output_type="latent"           # 返回隱空間張量
        )
        latents = result.images 

        # 2. 🌟 安全解碼 (修正 Bias 類型不匹配報錯)
        print(" 步驟 2: 安全處理 VAE 精度並解碼...")
        pipe.vae.to(dtype=torch.float32)
        latents = latents.to(dtype=torch.float32)
        
        # 務必除以 scaling_factor，否則顏色崩潰 (黑圖)
        scaling_factor = pipe.vae.config.scaling_factor
        decoded = pipe.vae.decode(latents / scaling_factor, return_dict=False)[0]
        ai_repair_pil = pipe.image_processor.postprocess(decoded, output_type="pil")[0]

    # --- 4. 後處理：導向濾波與拼圖報告 ---
    # 🌟 修改點 8：應用導向濾波修復邊緣
    ai_repair_np = cv2.cvtColor(np.array(ai_repair_pil), cv2.COLOR_RGB2BGR)
    print("🪄 應用導向濾波修復細節...")
    if hasattr(cv2, 'ximgproc'):
        final_repair_bgr = cv2.ximgproc.guidedFilter(guide=guide_np, src=ai_repair_np, radius=8, eps=0.02)
    else:
        final_repair_bgr = cv2.addWeighted(ai_repair_np, 0.8, guide_np, 0.2, 0)
    
    # 製作四格對比報告圖
    # [清洗後Canny] | [擾動輸入] | [最終結果] | [Ground Truth]
    res_rgb = cv2.cvtColor(final_repair_bgr, cv2.COLOR_BGR2RGB)
    
    # 我們把原始不合格的 Canny 也拼進去對比
    report = Image.new('RGB', (2048, 512))
    report.paste(cleaned_edge_pil.resize((512, 512)), (0, 0))    # 1. 強效清洗後 Canny
    report.paste(Image.fromarray(data['distorted']).resize((512, 512)), (512, 0)) # 2. 原不合格的Canny格
    report.paste(Image.fromarray(res_rgb).resize((512, 512)), (1024, 0)) # 3. 修復結果 (FP32+導向濾波)
    report.paste(Image.fromarray(data['original']).resize((512, 512)), (1536, 0))  # 4. Ground Truth木紋對照

    report_path = f"repair_check_v4_{target_npz.replace('.npz', '.png')}"
    report.save(report_path)
    print(f"✨ 高清修復報告已生成：{report_path}")

if __name__ == "__main__":
    run_precision_repair_refined_v4()