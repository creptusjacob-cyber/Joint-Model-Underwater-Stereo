"""
diffusion_unet.py — Stereo-Conditioned Diffusion U-Net

A U-Net that restores underwater images conditioned on:
  - Spatial condition map  : concat(coarse_disp, confidence) → spatial channels
  - FiLM conditioning      : B, β, coarse_disp, confidence  → per-channel scale/shift
  - Stereo cross-view info : F_L and F_R features inform each other (BidNet-style)

Architecture: Encoder–Bottleneck–Decoder with skip connections.
  - Input  : [B, 3 + 16, H, W]   (3 RGB + 16 spatial condition channels)
  - Output : [B, 3, H, W]        (enhanced image in [0, 1])

NOTE: This is a standalone architectural blueprint.
      In production, this U-Net would be initialized from PA-Diff's pre-trained
      weights and the input projection layer would be extended.

Ref: ARCHITECTURE_IMPLEMENTATION.md — Block 3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from joint_model.conditioning import FiLMLayer, ConditioningBuilder, SpatialConditionMap


# =============================================================================
# Building Blocks
# =============================================================================
class DoubleConv(nn.Module):
    """Two conv layers with GroupNorm and ReLU (U-Net standard block)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Downsampling: max pool + DoubleConv."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsampling: bilinear + DoubleConv (with skip connection)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle potential size mismatch at boundaries
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


# =============================================================================
# Stereo-Conditioned Diffusion U-Net
# =============================================================================
class StereoDiffusionUNet(nn.Module):
    """
    Conditions:
      - Spatial : coarse_disp + confidence → 16-channel spatial map, concat to RGB input
      - FiLM    : at each encoder and decoder level, conditioning vector c modulates features
      - Stereo  : F_L and F_R are added to the bottleneck (cross-view fusion)

    Input  : I_L or I_R [B, 3, H, W] + spatial_cond [B, 16, H, W] → [B, 19, H, W]
    Output : enhanced image [B, 3, H, W]
    """
    def __init__(self, cond_dim=128, spatial_cond_ch=16):
        super().__init__()
        in_ch = 3 + spatial_cond_ch   # RGB + spatial condition map

        # Encoder
        self.enc1 = DoubleConv(in_ch, 64)   # H × W
        self.enc2 = Down(64, 128)            # H/2 × W/2
        self.enc3 = Down(128, 256)           # H/4 × W/4
        self.enc4 = Down(256, 512)           # H/8 × W/8

        # Bottleneck
        self.bottleneck = DoubleConv(512, 512)

        # Stereo cross-view injection at bottleneck
        # F_L / F_R (from shared encoder) are at H/4 resolution, so we project them
        # to 512 channels and add to the H/8 bottleneck via adaptive pool
        self.stereo_proj = nn.Conv2d(96, 512, 1)  # 96 = feat_dim from encoder.py

        # Decoder
        self.dec4 = Up(512 + 512, 256)   # bottleneck + enc4 skip
        self.dec3 = Up(256 + 256, 128)
        self.dec2 = Up(128 + 128, 64)
        self.dec1 = Up(64  + 64,  32)

        # Output projection
        self.out_conv = nn.Conv2d(32, 3, 1)

        # FiLM layers at each resolution level
        self.film_enc1 = FiLMLayer(64,  cond_dim)
        self.film_enc2 = FiLMLayer(128, cond_dim)
        self.film_enc3 = FiLMLayer(256, cond_dim)
        self.film_enc4 = FiLMLayer(512, cond_dim)
        self.film_dec4 = FiLMLayer(256, cond_dim)
        self.film_dec3 = FiLMLayer(128, cond_dim)
        self.film_dec2 = FiLMLayer(64,  cond_dim)

    def forward(self, img, spatial_cond, cond_vec, F_stereo=None):
        """
        img          : [B, 3, H, W]       — raw degraded image (I_L or I_R)
        spatial_cond : [B, 16, H, W]      — spatial condition map (disp + conf)
        cond_vec     : [B, cond_dim]      — flat conditioning vector (B, β, disp, conf)
        F_stereo     : [B, 96, H/4, W/4] — feature map from the OTHER view (cross-view)

        Returns: enhanced [B, 3, H, W] in [0, 1]
        """
        # Concatenate image with spatial condition map
        x = torch.cat([img, spatial_cond], dim=1)   # [B, 19, H, W]

        # Encoder (with FiLM modulation at each level)
        s1 = self.film_enc1(self.enc1(x),  cond_vec)   # [B, 64,  H,   W]
        s2 = self.film_enc2(self.enc2(s1), cond_vec)   # [B, 128, H/2, W/2]
        s3 = self.film_enc3(self.enc3(s2), cond_vec)   # [B, 256, H/4, W/4]
        s4 = self.film_enc4(self.enc4(s3), cond_vec)   # [B, 512, H/8, W/8]

        # Bottleneck
        b = self.bottleneck(s4)   # [B, 512, H/8, W/8]

        # Stereo cross-view fusion at bottleneck
        if F_stereo is not None:
            # Project and pool F_stereo to bottleneck spatial size
            f_proj = self.stereo_proj(F_stereo)   # [B, 512, H/4, W/4]
            f_proj = F.adaptive_avg_pool2d(f_proj, b.shape[2:])  # [B, 512, H/8, W/8]
            b = b + f_proj

        # Decoder (with FiLM modulation and skip connections)
        d4 = self.film_dec4(self.dec4(b,  s4), cond_vec)   # [B, 256, H/4, W/4]
        d3 = self.film_dec3(self.dec3(d4, s3), cond_vec)   # [B, 128, H/2, W/2]
        d2 = self.film_dec2(self.dec2(d3, s2), cond_vec)   # [B, 64,  H,   W]
        d1 = self.dec1(d2, s1)                              # [B, 32,  H,   W]

        # Output: direct prediction (SeaDiff-style x0 prediction, not noise)
        return torch.sigmoid(self.out_conv(d1))


# =============================================================================
# Quick test
# =============================================================================
if __name__ == '__main__':
    print("=== Testing diffusion_unet.py ===\n")

    B, H, W = 1, 256, 256
    feat_dim = 96

    # Build conditioning inputs
    cond_builder = ConditioningBuilder(cond_dim=128)
    spatial_builder = SpatialConditionMap(out_channels=16)

    coarse_disp = torch.rand(B, 1, H, W) * 100
    confidence  = torch.rand(B, 1, H, W)
    B_val       = torch.rand(B, 3)
    beta_val    = torch.rand(B, 1) * 0.5

    cond_vec     = cond_builder(coarse_disp, confidence, B_val, beta_val)  # [B, 128]
    spatial_cond = spatial_builder(coarse_disp, confidence)                # [B, 16, H, W]
    F_stereo     = torch.rand(B, feat_dim, H // 4, W // 4)                # opposite view feature

    img = torch.rand(B, 3, H, W)

    # Run U-Net
    unet = StereoDiffusionUNet(cond_dim=128, spatial_cond_ch=16)
    enhanced = unet(img, spatial_cond, cond_vec, F_stereo=F_stereo)

    print(f"Enhanced image shape: {enhanced.shape}")   # [1, 3, 256, 256]
    print(f"Output range: [{enhanced.min().item():.3f}, {enhanced.max().item():.3f}]")
    print("\nDiffusion U-Net test passed!")
