import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
import lpips

# --- 1. 差分材质提取器 (V4 架构) ---
class AppearanceEncoder(nn.Module):
    def __init__(self, texture_dim=6):
        super(AppearanceEncoder, self).__init__()
        # 使用 ResNet18 作为特征提取基础
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2]) # 输出 7x7x512
        
        # 差异融合层
        self.diff_conv = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.GroupNorm(8, 256), 
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, texture_dim, kernel_size=1) # 最终输出 7x7x6
        )

    def forward(self, x_orig, x_dist):
        if x_orig.shape[-2:] != (224, 224):
            x_orig = F.interpolate(x_orig, size=(224, 224), mode='bilinear')
            x_dist = F.interpolate(x_dist, size=(224, 224), mode='bilinear')
            
        feat_orig = self.backbone(x_orig)
        feat_dist = self.backbone(x_dist)
        
        # 核心：计算特征空间差异
        diff = feat_dist - feat_orig
        z_tex_map = self.diff_conv(diff) 
        return z_tex_map

# --- 2. 數據集類 (包含像素級差異掩碼生成) ---
class TextureDiffDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]
        
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx], allow_pickle=True)
        img_o = data['obs_base']
        # 自動尋找擾動圖鍵名
        dist_key = next((k for k in data.keys() if k != 'obs_base' and 'task' not in k), list(data.keys())[1])
        img_d = data[dist_key]
        
        # 生成像素差異掩碼 (引導模型忽略陰影)
        # 只有像素變化顯著的地方（桌面變色）才被標記為 1
        pixel_diff = cv2.absdiff(img_o, img_d)
        pixel_diff_gray = cv2.cvtColor(pixel_diff, cv2.COLOR_BGR2GRAY)
        _, change_mask = cv2.threshold(pixel_diff_gray, 40, 255, cv2.THRESH_BINARY)
        
        # 縮放到 7x7 特徵圖尺寸
        c_mask_7x7 = cv2.resize(change_mask, (7, 7), interpolation=cv2.INTER_NEAREST) / 255.0

        def prep(img):
            img_res = cv2.resize(img, (224, 224))
            return torch.from_numpy(img_res).float().permute(2, 0, 1) / 255.0
            
        return prep(img_o), prep(img_d), torch.from_numpy(c_mask_7x7).float().unsqueeze(0)

# --- 3. 訓練主函數 ---
def train_v4():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset"
    
    model = AppearanceEncoder(texture_dim=6).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    lpips_fn = lpips.LPIPS(net='vgg').to(DEVICE)
    
    dataset = TextureDiffDataset(DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    print("🚀 開始 V4 訓練：雙圖差分輸入 + 像素門控引導...")

    for epoch in range(50):
        model.train()
        epoch_loss = 0
        for img_o, img_d, c_mask in dataloader:
            img_o, img_d, c_mask = img_o.to(DEVICE), img_d.to(DEVICE), c_mask.to(DEVICE)
            
            optimizer.zero_grad()
            
            # 獲取材質差異特徵圖 [B, 6, 7, 7]
            z_diff_map = model(img_o, img_d)
            diff_norm = torch.norm(z_diff_map, dim=1, keepdim=True) # [B, 1, 7, 7]
            
            # --- 核心損失函數 ---
            # 1. 正向引導：變色區域必須有特徵
            loss_pos = F.mse_loss(diff_norm * c_mask, c_mask)
            # 2. 負向抑制：陰影/不變區域特徵必須為 0 (權重加大)
            loss_neg = torch.mean(diff_norm * (1.0 - c_mask))
            # 3. 感知約束
            loss_percept = lpips_fn(img_o, img_d).mean()
            
            loss = 1.0 * loss_pos + 5.0 * loss_neg + 0.2 * loss_percept
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch % 5 == 0:
            print(f"Epoch [{epoch}] | Total Loss: {epoch_loss/len(dataloader):.4f} | Neg Loss (陰影抑制): {loss_neg.item():.4f}")

    torch.save(model.state_dict(), "appearance_encoder_v4.pth")
    print("✅ V4 訓練完成！權重已保存為 appearance_encoder_v4.pth")

if __name__ == "__main__":
    train_v4()