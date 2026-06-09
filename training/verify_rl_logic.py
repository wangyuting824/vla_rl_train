import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from transformers import CLIPTokenizer, CLIPTextModel

# ==================== 1. 物理特征提取器 (DINOv2) ====================
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        # 确保此路径在你的服务器上是正确的
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.projection = nn.Sequential(
            nn.Conv2d(2304, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512), nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )

    def forward(self, x_orig, x_dist):
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear', align_corners=False)
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear', align_corners=False)
        with torch.no_grad():
            layers_o = self.backbone.get_intermediate_layers(x_o, n=5)
            layers_d = self.backbone.get_intermediate_layers(x_d, n=5)
            indices = [4, 2, 0]
            def p(l): return l.reshape(l.shape[0], 32, 32, -1).permute(0, 3, 1, 2).contiguous()
            f = torch.cat([p(layers_o[i]) for i in indices] + [p(layers_d[i]) for i in indices], dim=1)
        return self.projection(f)

# ==================== 2. 生产版 RewardModel (严格对接 v5 权重) ====================
class RewardModelProduction(nn.Module):
    def __init__(self, clip_path, device):
        super().__init__()
        self.text_encoder = CLIPTextModel.from_pretrained(clip_path).to(device).eval()
        self.visual_encoder = AppearanceEncoderDINO(texture_dim=6).to(device).eval()
        
        # 🌟 必须与训练时的层名称一致：vis_projector, txt_projector, score_head
        self.vis_projector = nn.Linear(6, 128).to(device)
        self.txt_projector = nn.Linear(768, 128).to(device)
        self.score_head = nn.Sequential(
            nn.Linear(257, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        ).to(device)

    def forward(self, img_rep, img_orig, img_dist, ids):
        with torch.no_grad():
            z_map_rep = self.visual_encoder(img_rep, img_dist)
            z_map_orig = self.visual_encoder(img_orig, img_dist)
            txt_raw = self.text_encoder(ids).pooler_output.detach().float()
            
            vis_feat = F.normalize(self.vis_projector(z_map_rep.mean(dim=(2, 3))), dim=-1)
            txt_feat = F.normalize(self.txt_projector(txt_raw), dim=-1)
            fid = F.cosine_similarity(z_map_rep.view(z_map_rep.size(0), -1), 
                                     z_map_orig.view(z_map_orig.size(0), -1), dim=-1).unsqueeze(-1)
            
            return self.score_head(torch.cat([vis_feat, txt_feat, fid], dim=-1))

# ==================== 3. 运行可视化模拟 ====================
def run_visual_simulation():
    DEVICE = "cuda:1"
    CLIP_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0/text_encoder"
    WEIGHT_PATH = "/data/wyt/vla_rl_train/saves/reward_model_v5.pth"
    # 请确保此 NPZ 文件路径存在，或者修改为一个真实存在的路径
    TEST_NPZ = "/data/wyt/vla_rl_train/training/libero_texture_dataset/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_table_1.npz"

    print(f"[INFO] Initializing Visual Validation...")
    
    # 初始化并加载权重
    model = RewardModelProduction(CLIP_PATH, DEVICE)
    if os.path.exists(WEIGHT_PATH):
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
        print(f"[SUCCESS] Weights loaded from {WEIGHT_PATH}")
    else:
        print(f"[ERROR] Weight file not found at {WEIGHT_PATH}")
        return

    model.eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_PATH)

    # 准备图像
    if not os.path.exists(TEST_NPZ):
        print(f"[ERROR] Test data not found: {TEST_NPZ}")
        return
        
    data = np.load(TEST_NPZ)
    obs_base = data['obs_base'] 
    obs_dist = data['obs_dist'] 
    # 模拟“中间态”修复效果：50% 混合
    obs_mid = (obs_base * 0.5 + obs_dist * 0.5).astype(np.uint8)

    def to_tensor(img):
        return torch.from_numpy(img).permute(2,0,1).float().unsqueeze(0).to(DEVICE) / 127.5 - 1.0

    img_o, img_d, img_m = to_tensor(obs_base), to_tensor(obs_dist), to_tensor(obs_mid)
    ids_pos = tokenizer("Restore original wood texture.", return_tensors="pt").input_ids.to(DEVICE)

    # 计算打分
    with torch.no_grad():
        score_perfect = model(img_o, img_o, img_d, ids_pos).item()
        score_partial = model(img_m, img_o, img_d, ids_pos).item()
        score_failed  = model(img_d, img_o, img_d, ids_pos).item()

    # 绘制可视化图表
    plt.figure(figsize=(18, 6))
    
    cases = [
        {"img": obs_base, "title": f"Ground Truth\nScore: {score_perfect:.4f}", "color": "green"},
        {"img": obs_mid,  "title": f"Partial Repair (50%)\nScore: {score_partial:.4f}", "color": "orange"},
        {"img": obs_dist, "title": f"Distorted Input\nScore: {score_failed:.4f}", "color": "red"}
    ]
    
    for i, case in enumerate(cases):
        plt.subplot(1, 3, i+1)
        plt.imshow(case["img"])
        plt.title(case["title"], fontsize=14, color=case["color"], fontweight='bold')
        plt.axis('off')

    plt.suptitle("Reward Model Perception Test: Texture Fidelity Evaluation", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    save_path = "reward_visual_check.png"
    plt.savefig(save_path)
    print(f"\n[COMPLETE] Visualization saved to {save_path}")
    print(f"[METRIC] Reward Gradient: {score_perfect:.4f} (Ideal) -> {score_partial:.4f} (Mid) -> {score_failed:.4f} (Bad)")

if __name__ == "__main__":
    run_visual_simulation()