import torch
import torch.nn as nn
import numpy as np

# 保持結構一致
class TextureAdapter(nn.Module):
    def __init__(self, texture_dim=6, sd_embed_dim=2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(texture_dim, 512),
            nn.ReLU(),
            nn.Linear(512, sd_embed_dim)
        )
    def forward(self, z_tex):
        return self.proj(z_tex)

def check_adapter():
    DEVICE = "cuda:1"
    # ⚠️ 注意：這裡要指向你使用新數據（v4版）重新訓練後的權重
    ADAPTER_PATH = "checkpoints/adapter_new_v4.pth" 
    
    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ 找不到新權重 {ADAPTER_PATH}，請先完成新數據的訓練！")
        return

    # 模擬兩組不同的特徵 (假設仍為 6 維)
    # 這裡的數值應該從你新生成的 .npz 中提取，或者模擬有顯著差異的輸入
    z_tex_bricks = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=DEVICE)
    z_tex_carbon = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], device=DEVICE)

    adapter = TextureAdapter(texture_dim=6).to(DEVICE)
    adapter.load_state_dict(torch.load(ADAPTER_PATH))
    adapter.eval()

    with torch.no_grad():
        emb_bricks = adapter(z_tex_bricks)
        emb_carbon = adapter(z_tex_carbon)

    # 3. 關鍵驗證：計算餘弦相似度
    # 如果相似度接近 1.0，說明 Adapter 沒學會區分材質
    cos = nn.CosineSimilarity(dim=1)
    similarity = cos(emb_bricks, emb_carbon).item()

    print(f"✅ Adapter 驗證報告")
    print("-" * 50)
    print(f"🧱 Bricks 均值: {emb_bricks.mean().item():.4f}, 標準差: {emb_bricks.std().item():.4f}")
    print(f"🏎️ Carbon 均值: {emb_carbon.mean().item():.4f}, 標準差: {emb_carbon.std().item():.4f}")
    print(f"🤔 材質間 Embedding 相似度: {similarity:.4f}") 
    print("-" * 50)
    
    if similarity > 0.95:
        print("⚠️ 警告：不同材質的輸出太像了，模型可能發生了塌陷（Mode Collapse）。")
    else:
        print("🎉 恭喜：Adapter 輸出的特徵具有區分度！")

if __name__ == "__main__":
    import os
    check_adapter()