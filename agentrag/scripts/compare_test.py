"""精确对比: 带/不带 color_prior 调制的区别"""
import torch, torch.nn.functional as F, numpy as np, sys, os, cv2
sys.path.insert(0, '.')
from membrane_enhance.models.model import MembraneNet

device = torch.device("cuda")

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

# Test A: SmallerMembraneNet WITHOUT color_prior (same as bisect test 7)
class NoModMembraneNet(MembraneNet):
    def forward(self, x, return_aux=False):
        feat = self.stem(x)
        skips = [feat]
        for enc in self.encoders:
            skip, feat = enc(feat)
            skips.append(skip)
        feat = self.bottleneck(feat)
        for dec in self.decoders:
            skip = skips.pop()
            feat = dec(feat, skip)
        stem_skip = skips.pop()
        feat = self.final_fusion(torch.cat([feat, stem_skip], dim=1))
        return self.output_conv(feat)

print("Test A: WITHOUT color_prior modulation")
torch.manual_seed(42)
model_a = NoModMembraneNet(
    encoder_channels=[32,64,128,256],
    bottleneck_embed_dim=256, bottleneck_heads=4,
    bottleneck_window=8, bottleneck_blocks=2,
).to(device)

optimizer = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
for step in range(150):
    model_a.train()
    optimizer.zero_grad()
    pred = model_a(raw_t)
    loss = F.l1_loss(pred, ref_t)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
    optimizer.step()
    if (step+1) % 50 == 0:
        mse = F.mse_loss(pred.detach(), ref_t).item()
        psnr = 10*np.log10(1.0/mse) if mse>0 else 100
        print(f"  Step {step+1:3d}: L1={loss.item():.4f}, PSNR={psnr:.1f} dB")
mse = F.mse_loss(pred.detach(), ref_t).item()
print(f"FINAL PSNR (no mod): {10*np.log10(1.0/mse):.1f} dB")

# Test B: SmallerMembraneNet WITH color_prior (full forward)
print("\nTest B: WITH color_prior modulation (full forward)")
torch.manual_seed(42)
model_b = MembraneNet(
    encoder_channels=[32,64,128,256],
    bottleneck_embed_dim=256, bottleneck_heads=4,
    bottleneck_window=8, bottleneck_blocks=2,
).to(device)

optimizer = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
for step in range(150):
    model_b.train()
    optimizer.zero_grad()
    pred = model_b(raw_t)
    loss = F.l1_loss(pred, ref_t)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
    optimizer.step()
    if (step+1) % 50 == 0:
        mse = F.mse_loss(pred.detach(), ref_t).item()
        psnr = 10*np.log10(1.0/mse) if mse>0 else 100
        print(f"  Step {step+1:3d}: L1={loss.item():.4f}, PSNR={psnr:.1f} dB")
mse = F.mse_loss(pred.detach(), ref_t).item()
print(f"FINAL PSNR (with mod): {10*np.log10(1.0/mse):.1f} dB")

print("\nDONE")
