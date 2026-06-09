import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import CLIPTextModel, CLIPTokenizer
import os

# ==================== 1. 模型结构定义 (必须与你训练时完全一致) ====================
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        # 注意：确保此路径指向你的本地 DINOv2 仓库
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.projection = nn.Sequential(
            nn.Conv2d(2304, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512), nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )

    def forward(self, x_orig, x_dist):
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear')
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear')
        with torch.no_grad():
            l_o = self.backbone.get_intermediate_layers(x_o, n=5)
            l_d = self.backbone.get_intermediate_layers(x_d, n=5)
            indices = [4, 2, 0]
            def p(l): return l.reshape(l.shape[0], 32, 32, -1).permute(0, 3, 1, 2).contiguous()
            f = torch.cat([p(l_o[i]) for i in indices] + [p(l_d[i]) for i in indices], dim=1)
        return self.projection(f)

class RewardModel(nn.Module):
    def __init__(self, clip_path, device):
        super().__init__()
        self.text_encoder = CLIPTextModel.from_pretrained(clip_path).to(device).eval()
        self.visual_encoder = AppearanceEncoderDINO().to(device).eval()
        # 🌟 再次强调：这里必须是 3 层，对应你的 v5.pth
        self.score_head = nn.Sequential(
            nn.Linear(775, 256),
            nn.GELU(),
            nn.Linear(256, 1)
        ).to(device)

    def forward(self, img_rep, img_orig, img_dist, ids):
        if ids.size(1) > 77: ids = ids[:, :77]
        with torch.no_grad():
            z_rep = self.visual_encoder(img_rep, img_dist)
            z_orig = self.visual_encoder(img_orig, img_dist)
            fid = F.cosine_similarity(z_rep.view(z_rep.size(0), -1), 
                                     z_orig.view(z_orig.size(0), -1), dim=-1).unsqueeze(-1)
            txt = F.normalize(self.text_encoder(ids).pooler_output, dim=-1)
            vis = z_rep.mean(dim=(2, 3))
        return self.score_head(torch.cat([vis, txt, fid], dim=-1))

# ==================== 2. 自动化验证逻辑 ====================
def main():
    # --- 配置 ---
    DEVICE = "cuda:1" # 使用显存相对较松的卡
    REWARD_PTH = "/data/wyt/vla_rl_train/saves/reward_model_v5.pth"
    CLIP_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0/text_encoder"
    TEST_NPZ = "/data/wyt/vla_rl_train/training/libero_texture_dataset/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_table_1.npz"

    print(f"🧐 正在对 Reward Model 进行『逻辑体检』...")

    # 1. 加载模型
    reward_net = RewardModel(CLIP_PATH, DEVICE)
    reward_net.load_state_dict(torch.load(REWARD_PTH, map_location=DEVICE))
    reward_net.eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_PATH)

    # 2. 准备数据
    data = np.load(TEST_NPZ)
    img_o = torch.from_numpy(data['obs_base']).permute(2,0,1).float().unsqueeze(0).to(DEVICE) / 127.5 - 1.0
    img_d = torch.from_numpy(data['obs_dist']).permute(2,0,1).float().unsqueeze(0).to(DEVICE) / 127.5 - 1.0
    
    # 3. 定义测试场景
    # 场景 A: 完美修复 + 正确指令
    ids_good = tokenizer("Restore natural wood grain texture", return_tensors="pt", padding=True).input_ids.to(DEVICE)
    # 场景 B: 几乎无关的指令
    ids_random = tokenizer("A blue sky with white clouds", return_tensors="pt", padding=True).input_ids.to(DEVICE)

    print("\n--- 正在计算各项指标 ---")
    with torch.no_grad():
        # Case 1: 完美修复得分 (理想状态)
        score_perfect = reward_net(img_o, img_o, img_d, ids_good)
        
        # Case 2: 完全没修得分 (拿损坏图去对比原图)
        score_no_fix = reward_net(img_d, img_o, img_d, ids_good)
        
        # Case 3: 指令跑题得分 (图是对的，但指令在乱说)
        score_bad_text = reward_net(img_o, img_o, img_d, ids_random)

    # 4. 打印报告
    print("\n" + "="*50)
    print(f"🌟 [场景 A] 完美修复 (原图 + 对题): {score_perfect.item():.4f}")
    print(f"💀 [场景 B] 完全没修 (坏图 + 对题): {score_no_fix.item():.4f}")
    print(f"❓ [场景 C] 指令跑题 (原图 + 乱说): {score_bad_text.item():.4f}")
    print("="*50)

    # 5. 自动判定
    is_visual_ok = score_perfect > score_no_fix
    is_text_ok = score_perfect > score_bad_text

    if is_visual_ok and is_text_ok:
        print("\n✅ 结论: Reward Model 逻辑完全正确！")
        print("   它能识别出纹理的修复，也能识别出指令的相关性。")
    elif not is_visual_ok:
        print("\n❌ 结论: 视觉判别失效！")
        print("   它分不出原图和损坏图的区别，请检查 DINO 训练数据或 Fidelity 权重。")
    elif not is_text_ok:
        print("\n❌ 结论: 文本判别失效！")
        print("   它分不出指令是否相关，请检查 CLIP 部分的训练。")

if __name__ == "__main__":
    main()