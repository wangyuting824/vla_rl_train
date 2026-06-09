import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm

# ==================== 1. Core Architecture (DINOv2 + CLIP) ====================
class AppearanceEncoderDINO(nn.Module):
    """
    Appearance feature extraction backbone based on DINOv2.
    Focuses on high-frequency texture restoration and spatial consistency.
    """
    def __init__(self, texture_dim=6):
        super().__init__()
        # Load pre-trained DINOv2 backbone from local repository
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.projection = nn.Sequential(
            nn.Conv2d(2304, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512), nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1), nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )

    def forward(self, x_orig, x_dist):
        # Multi-scale feature fusion logic
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear', align_corners=False)
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear', align_corners=False)
        with torch.no_grad():
            layers_o = self.backbone.get_intermediate_layers(x_o, n=5)
            layers_d = self.backbone.get_intermediate_layers(x_d, n=5)
            indices = [4, 2, 0] # Select specific attention layers for texture analysis
            def p(l): return l.reshape(l.shape[0], 32, 32, -1).permute(0, 3, 1, 2).contiguous()
            f = torch.cat([p(layers_o[i]) for i in indices] + [p(layers_d[i]) for i in indices], dim=1)
        return self.projection(f)

class RewardModel(nn.Module):
    """
    Multi-modal Reward Model for Vision-Language Alignment.
    Integrates visual fidelity (DINO) and semantic alignment (CLIP).
    """
    def __init__(self, clip_path, device):
        super().__init__()
        self.text_encoder = CLIPTextModel.from_pretrained(clip_path).to(device).eval()
        self.visual_encoder = AppearanceEncoderDINO().to(device).eval()
        
        # Latent space projection layers
        self.vis_projector = nn.Linear(6, 128).to(device)
        self.txt_projector = nn.Linear(768, 128).to(device)
        
        # MLP Scoring Head (Multi-modal Fusion)
        self.score_head = nn.Sequential(
            nn.Linear(128 + 128 + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        ).to(device)

    def forward(self, img_rep, img_orig, img_dist, ids):
        if ids.size(1) > 77: ids = ids[:, :77]
        
        with torch.no_grad():
            z_map_rep = self.visual_encoder(img_rep, img_dist)
            z_map_orig = self.visual_encoder(img_orig, img_dist)
            txt_raw = self.text_encoder(ids).pooler_output.detach().float()
        
        # Normalize embeddings to align magnitudes across modalities
        vis_feat = F.normalize(self.vis_projector(z_map_rep.mean(dim=(2, 3))), dim=-1)
        txt_feat = F.normalize(self.txt_projector(txt_raw), dim=-1)
        
        # Calculate Visual Fidelity (Cosine Similarity)
        fid = F.cosine_similarity(z_map_rep.view(z_map_rep.size(0), -1), 
                                 z_map_orig.view(z_map_orig.size(0), -1), dim=-1).unsqueeze(-1)
        
        # Feature concatenation: [Vis(128), Txt(128), Fid(1)]
        return self.score_head(torch.cat([vis_feat, txt_feat, fid], dim=-1))

# ==================== 2. Dataset Management ====================
class HybridContrastiveDataset(Dataset):
    def __init__(self, data_dir):
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]
        self.pos_prompts = [
            "Restore original wood texture.",
            "Repair the table surface grain.",
            "Accurately fix distorted textures."
        ]
        self.neg_prompts = [
            "Paint the surface black.",
            "Generate random noisy background.",
            "Apply gaussian blur to the scene."
        ]

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        # Standardize pixel range to [-1, 1]
        img_o = torch.from_numpy(data['obs_base']).permute(2, 0, 1).float() / 127.5 - 1.0
        img_d = torch.from_numpy(data['obs_dist']).permute(2, 0, 1).float() / 127.5 - 1.0
        return img_o, img_d, np.random.choice(self.pos_prompts), np.random.choice(self.neg_prompts)

# ==================== 3. Training Engine (Visual-Centric Optimization) ====================
def train_engine():
    # Environment Configuration
    CLIP_PATH = "/data/wyt-stream/stable-diffusion-xl-base-1.0/text_encoder"
    NPZ_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    SAVE_PATH = "/data/wyt/vla_rl_train/saves/reward_model_v5.pth"
    DEVICE = "cuda:1"
    
    # Hyperparameters
    LR = 2e-4
    EPOCHS = 50
    BATCH_SIZE = 8
    MARGIN = 0.5
    VISUAL_WEIGHT = 0.8  # Visual-Centric Strategy
    TEXT_WEIGHT = 0.2

    # Model Initialization
    model = RewardModel(CLIP_PATH, DEVICE).to(torch.float32)
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_PATH)
    dataloader = DataLoader(HybridContrastiveDataset(NPZ_DIR), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    print(f"[INFO] Initializing Visual-Centric Contrastive Training...")
    print(f"[INFO] Strategy: Visual Weight={VISUAL_WEIGHT}, Text Weight={TEXT_WEIGHT}, Margin={MARGIN}")

    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for img_o, img_d, p_g, p_b in pbar:
            img_o, img_d = img_o.to(DEVICE), img_d.to(DEVICE)
            
            # Encode contrastive text pairs
            ids_g = tokenizer(list(p_g), padding=True, truncation=True, return_tensors="pt").input_ids.to(DEVICE)
            ids_b = tokenizer(list(p_b), padding=True, truncation=True, return_tensors="pt").input_ids.to(DEVICE)

            # Triplet scores
            s_ideal = model(img_o, img_o, img_d, ids_g)    # Ground Truth Pair
            s_vis_err = model(img_d, img_o, img_d, ids_g)  # Visual Distortion Case
            s_txt_err = model(img_o, img_o, img_d, ids_b)  # Semantic Misalignment Case

            # Hinge Loss Calculation
            loss_visual = torch.relu(MARGIN - (s_ideal - s_vis_err)).mean()
            loss_semantic = torch.relu(MARGIN - (s_ideal - s_txt_err)).mean()
            
            # Weighted Multi-task Optimization
            total_loss = VISUAL_WEIGHT * loss_visual + TEXT_WEIGHT * loss_semantic

            if total_loss > 0:
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            pbar.set_postfix({
                "v_loss": f"{loss_visual.item():.4f}", 
                "t_loss": f"{loss_semantic.item():.4f}",
                "total": f"{total_loss.item():.4f}"
            })

        # Checkpoint Management
        if (epoch + 1) % 10 == 0:
            ckpt_path = SAVE_PATH.replace(".pth", f"_epoch{epoch+1}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"[SUCCESS] Checkpoint saved: {ckpt_path}")

    # Save Final Production Model
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"[COMPLETED] Training pipeline finished. Optimized model: {SAVE_PATH}")

if __name__ == "__main__":
    train_engine()