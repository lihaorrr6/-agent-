"""最终验证：确认修复后的架构可以正常过拟合"""
import torch, torch.nn.functional as F, numpy as np, sys, os, cv2
sys.path.insert(0, '.')
from membrane_enhance.models.model import MembraneNet, count_parameters
from membrane_enhance.losses.loss import CombinedLoss

device = torch.device("cuda")
print(f"Device: {device}")

# Load data
raw_dir = "UIEB_Dataset-main/UIEB Dataset/raw/UIEB_raw_reName"
ref_dir = "UIEB_Dataset-main/UIEB Dataset/reference/UIEB_reference_reName"
raw_files = sorted(os.listdir(raw_dir))
raw_img = cv2.imread(os.path.join(raw_dir, raw_files[0]))
ref_img = cv2.imread(os.path.join(ref_dir, raw_files[0]))
raw_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
ref_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
raw_t = torch.from_numpy(raw_rgb).permute(2,0,1).unsqueeze(0).to(device)
ref_t = torch.from_numpy(ref_rgb).permute(2,0,1).unsqueeze(0).to(device)
raw_t = F.interpolate(raw_t, size=(256,256), mode='bilinear')
ref_t = F.interpolate(ref_t, size=(256,256), mode='bilinear')

# Build model
model = MembraneNet(
    encoder_channels=[32,64,128,256],
    bottleneck_embed_dim=256, bottleneck_heads=4,
    bottleneck_window=8, bottleneck_blocks=2,
).to(device)
p = count_parameters(model)
print(f"Model: {p['total_M']:.2f}M params")

# Test 1: Single batch overfit
print("\n--- Single batch overfit test ---")
criterion = CombinedLoss(w_l1=1.0, w_ssim=0.2, w_color=0.1, w_edge=0.05).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(200):
    model.train()
    optimizer.zero_grad()
    pred = model(raw_t)
    losses = criterion(pred, ref_t)
    loss = losses['total']
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if (step+1) % 50 == 0:
        with torch.no_grad():
            mse = F.mse_loss(pred, ref_t).item()
            psnr = 10*np.log10(1.0/mse) if mse>0 else 100
        print(f"  Step {step+1:3d}: Loss={loss.item():.4f}, L1={losses['l1']:.4f}, PSNR={psnr:.1f} dB")

with torch.no_grad():
    mse = F.mse_loss(model(raw_t), ref_t).item()
    psnr = 10*np.log10(1.0/mse) if mse>0 else 100
print(f"FINAL: PSNR={psnr:.1f} dB")

if psnr > 25:
    print("\n[PASS] Model can overfit single image. Ready for full training!")
elif psnr > 15:
    print(f"\n[WARN] PARTIAL: PSNR={psnr:.1f} dB, can train but may need tuning")
else:
    print(f"\n[FAIL] PSNR={psnr:.1f} dB, still broken")
