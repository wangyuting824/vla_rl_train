import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ================= 1. 定义数据集 =================
class BridgeDataset(Dataset):
    def __init__(self, data_dir):
        self.files = glob.glob(os.path.join(data_dir, "*.pt"))
        if not self.files:
            raise ValueError(f"❌ 在 {data_dir} 没有找到任何 .pt 文件！")
        
    def __len__(self):
        return len(self.files)
        
    def __getitem__(self, idx):
        data = torch.load(self.files[idx])
        # 将文本向量形状从 [1, 768] 变为 [768]
        text_feat = data["text"].squeeze(0).float()
        # 将视觉向量形状从 [1, 6, 32, 32] 变为 [6, 32, 32]
        visual_feat = data["z_map"].squeeze(0).float()
        return text_feat, visual_feat

# ================= 2. 定义桥接模型 =================
class Text2VisualBridge(nn.Module):
    def __init__(self, text_dim=768, visual_dim=6, spatial_size=32):
        super().__init__()
        self.visual_dim = visual_dim
        self.spatial_size = spatial_size
        self.proj = nn.Sequential(
            nn.Linear(text_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, visual_dim * spatial_size * spatial_size)
        )
        # 初始化非常重要，避免初始梯度爆炸
        nn.init.normal_(self.proj[2].weight, std=0.01)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, text_embeds):
        x = self.proj(text_embeds)
        return x.view(-1, self.visual_dim, self.spatial_size, self.spatial_size)

# ================= 3. 训练主循环 =================
def main():
    DEVICE = "cuda:0"
    BATCH_SIZE = 32  # 你的数据集是 252 条，Batch设为32比较合适
    EPOCHS = 100      
    SAVE_DIR = "checkpoints_vla_v5"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    print("加载数据集...")
    dataset = BridgeDataset("/data/wyt/vla_rl_train/data/bridge_features/")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"✅ 数据集加载成功，共 {len(dataset)} 条样本")
    
    print("初始化 Bridge 模型...")
    model = Text2VisualBridge().to(DEVICE)
    model.train()
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss() 
    
    print(f"🚀 开始训练 (共 {EPOCHS} 轮)...")
    for epoch in range(EPOCHS):
        total_loss = 0
        for text_embed, target_z_map in dataloader:
            text_embed = text_embed.to(DEVICE)
            target_z_map = target_z_map.to(DEVICE)
            
            optimizer.zero_grad()
            
            # 模型预测的 z_map
            predicted_z_map = model(text_embed)
            
            # 计算预测值和 DINO 真实提取值的误差
            loss = criterion(predicted_z_map, target_z_map)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1:3d}/{EPOCHS}] - MSE Loss: {avg_loss:.6f}")
            
    # 4. 保存模型
    save_path = os.path.join(SAVE_DIR, "text_bridge_final.pth")
    torch.save(model.state_dict(), save_path)
    print("="*50)
    print(f"✨ 训练完成！Bridge 权重已保存至: {save_path}")
    print("="*50)

if __name__ == "__main__":
    main()