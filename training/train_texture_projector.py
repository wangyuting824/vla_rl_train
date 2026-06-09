import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
import cv2
from torchvision.models import vgg19

# ==================== 1. 感知损失 (VGG Loss) ====================
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(weights='IMAGENET1K_V1').features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        x = (x + 1.0) / 2.0
        y = (y + 1.0) / 2.0
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        return F.mse_loss(self.vgg(x), self.vgg(y))

# ==================== 2. 对比损失 (Contrastive Loss) ====================
def info_nce_loss(features, labels, temperature=0.07):
    """
    解决区分度问题：拉近同场景特征，拉远异场景特征
    """
    features = F.normalize(features, p=2, dim=1)
    logits = torch.matmul(features, features.T) / temperature
    
    # 构造正负样本掩码
    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)
    
    logits_mask = torch.scatter(
        torch.ones_like(mask), 1,
        torch.arange(features.shape[0]).view(-1, 1).to(features.device), 0
    )
    mask = mask * logits_mask
    
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
    
    mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
    return -mean_log_prob_pos.mean()

# ==================== 3. ProMax 外观编码器 (分辨率增强版) ====================
class AppearanceEncoderDINO(nn.Module):
    def __init__(self, texture_dim=6):
        super().__init__()
        self.backbone = torch.hub.load('/data/wyt/dinov2_repo', 'dinov2_vits14', source='local')
        self.total_embed_dim = 2304
        self.projection = nn.Sequential(
            nn.Conv2d(self.total_embed_dim, 512, kernel_size=3, padding=1),
            nn.GroupNorm(8, 512),
            nn.GELU(),
            nn.Conv2d(512, 256, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(256, texture_dim, kernel_size=1)
        )

    def forward(self, x_orig, x_dist):
        # 优化点 3：增加输入分辨率到 448x448，提升边缘敏感度
        x_o = F.interpolate(x_orig, size=(448, 448), mode='bilinear', align_corners=False)
        x_d = F.interpolate(x_dist, size=(448, 448), mode='bilinear', align_corners=False)

        with torch.no_grad():
            layers_o = self.backbone.get_intermediate_layers(x_o, n=5)
            layers_d = self.backbone.get_intermediate_layers(x_d, n=5)
            indices = [4, 2, 0]

            def process_layer(layer_output):
                batch_size = layer_output.shape[0]
                channels = layer_output.shape[2]
                
                # 在 448 分辨率下，Token 数量为 (448/14)^2 = 1024
                tokens = layer_output
                target_n = 1024 
                current_n = tokens.shape[1]
                
                if current_n < target_n:
                    padding = torch.zeros((batch_size, target_n - current_n, channels), device=tokens.device)
                    tokens = torch.cat([tokens, padding], dim=1)
                elif current_n > target_n:
                    tokens = tokens[:, :target_n, :]
                
                # 重新调整为 32x32 的特征图
                return tokens.reshape(batch_size, 32, 32, channels).permute(0, 3, 1, 2).contiguous()

            f_o = torch.cat([process_layer(layers_o[i]) for i in indices], dim=1)
            f_d = torch.cat([process_layer(layers_d[i]) for i in indices], dim=1)
            f_combined = torch.cat([f_o, f_d], dim=1)

        return self.projection(f_combined)

# ==================== 4. 增强版数据集类 (数据清洗版) ====================
class NPZTextureDataset(Dataset):
    def __init__(self, data_dir):
        self.all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]
        if not self.all_files:
            raise RuntimeError(f"找不到数据：{data_dir}")
        
        # 建立场景标签映射 (用于对比损失)
        self.scene_to_idx = {scene: i for i, scene in enumerate(sorted(list(set([os.path.basename(f).split('_')[0] for f in self.all_files]))))}
        print(f" 加载完成: {len(self.all_files)} 个样本, 包含 {len(self.scene_to_idx)} 个不同材质场景")

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        file_path = self.all_files[idx]
        sample = np.load(file_path)
        
        # 提取场景标签
        scene_name = os.path.basename(file_path).split('_')[0]
        scene_label = self.scene_to_idx[scene_name]

        img_o = torch.from_numpy(sample['obs_base']).permute(2, 0, 1).float() / 127.5 - 1.0
        img_d = torch.from_numpy(sample['obs_dist']).permute(2, 0, 1).float() / 127.5 - 1.0
        
        # 优化点 4：检查并清洗 SAM 掩码
        mask_np = sample['table_mask'].astype(np.uint8)
        # 闭运算：填充桌面内部小黑孔
        kernel = np.ones((5, 5), np.uint8)
        mask_cleaned = cv2.morphologyEx(mask_np, cv2.MORPH_CLOSE, kernel)
        # 腐蚀：向内收缩边缘，防止物体边界颜色污染纹理特征
        mask_cleaned = cv2.erode(mask_cleaned, kernel, iterations=1)
        
        mask = torch.from_numpy(mask_cleaned).float() / 255.0
        return img_o, img_d, mask, scene_label

# ==================== 5. 训练主循环 ====================
def train():
    DATA_DIR = "/data/wyt/vla_rl_train/training/libero_texture_dataset/"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 16
    EPOCHS = 50 
    LR = 5e-5 # 引入对比损失后调低学习率以保证收敛稳定性

    encoder = AppearanceEncoderDINO(texture_dim=6).to(DEVICE)
    vgg_loss_fn = VGGPerceptualLoss().to(DEVICE)
    optimizer = optim.AdamW(encoder.projection.parameters(), lr=LR)

    dataloader = DataLoader(NPZTextureDataset(DATA_DIR), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    print(f" 启动 ProMax 优化版训练器 (分辨率 448 + 对比学习 + 强效屏蔽)...")

    for epoch in range(EPOCHS):
        encoder.train()
        total_epoch_loss = 0

        for i, (img_o, img_d, table_mask, scene_labels) in enumerate(dataloader):
            img_o, img_d, table_mask = img_o.to(DEVICE), img_d.to(DEVICE), table_mask.to(DEVICE)
            scene_labels = scene_labels.to(DEVICE)
            optimizer.zero_grad()

            # 1. 前向传播
            z_map = encoder(img_o, img_d)
            z_mag = torch.norm(z_map, dim=1, keepdim=True)

            # 2. 掩码尺度对齐 (32x32 分辨率)
            mask_low = F.interpolate(table_mask.unsqueeze(1), size=z_mag.shape[2:], mode='nearest')
            obj_mask_low = 1.0 - mask_low

            # 3. 组合 Loss 计算
            # (A) 桌面重建 Loss
            loss_table = F.mse_loss(z_mag * mask_low, mask_low)
            
            # 优化点 1：强化物体屏蔽 (Hard Object Masking) 提升权重到 50.0
            loss_obj_preserve = torch.mean(z_mag * obj_mask_low) * 50.0
            
            # (C) 纹理平滑 Loss
            loss_smooth = torch.mean(torch.abs(z_map[:, :, :, :-1] - z_map[:, :, :, 1:])) + \
                          torch.mean(torch.abs(z_map[:, :, :-1, :] - z_map[:, :, 1:, :]))

            # (D) VGG 感知 Loss
            z_mag_up = F.interpolate(z_mag, size=(256, 256), mode='bilinear')
            loss_vgg = vgg_loss_fn(z_mag_up * table_mask.unsqueeze(1), table_mask.unsqueeze(1))

            # 优化点 2：引入对比损失 (Contrastive Loss) 解决不同桌面的区分度问题
            # 首先计算桌面区域的全局平均特征向量 [B, 6]
            denom = mask_low.sum(dim=(2, 3)) + 1e-6
            texture_vec = (z_map * mask_low).sum(dim=(2, 3)) / denom
            loss_contrast = info_nce_loss(texture_vec, scene_labels)

            # 总 Loss 权重分配：平衡定位(Table/Obj)与区分度(Contrast/VGG)
            total_loss = 100.0 * loss_table + 10.0 * loss_vgg + loss_obj_preserve + \
                         1.0 * loss_contrast + 0.1 * loss_smooth

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.projection.parameters(), 1.0)
            optimizer.step()

            total_epoch_loss += total_loss.item()

            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Step [{i}/{len(dataloader)}] "
                      f"Total: {total_loss.item():.4f} (Obj_Hard_Mask: {loss_obj_preserve.item():.4f}, Contrast: {loss_contrast.item():.4f})")

        print(f"===> Epoch {epoch+1} 平均 Loss: {total_epoch_loss/len(dataloader):.4f}")
        torch.save(encoder.state_dict(), "best_encoder_table_final.pth")

if __name__ == "__main__":
    train()