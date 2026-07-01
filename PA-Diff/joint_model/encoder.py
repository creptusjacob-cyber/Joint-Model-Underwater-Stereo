"""
encoder.py — Shared Feature Encoder + Physical Parameter Estimator

A single encoder processes both I_L and I_R with shared weights.
Outputs:
  - F_L, F_R : visual feature maps at 1/4 resolution
  - B         : background light per RGB channel  [B, 3]
  - β         : attenuation coefficient per channel [B, 1]

Architecture: ResNet-style encoder (adapted from IGEV's BasicEncoder)
              with a separate MLP head for physical parameter regression.

Ref: ARCHITECTURE_IMPLEMENTATION.md — Block 1
     IGEV-Stereo/core/extractor.py  — BasicEncoder (source)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Residual Block (reused from IGEV BasicEncoder pattern)
# =============================================================================
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + self.shortcut(x))


# =============================================================================
# Shared Feature Encoder
# =============================================================================
class SharedFeatureEncoder(nn.Module):
    """
    Processes I_L and I_R with shared weights.
    
    Input : [B, 3, H, W]  — raw degraded image (normalized to [0,1])
    Output: [B, feat_dim, H/4, W/4]  — feature map

    The same instance is called on I_L and then I_R, so weights
    are shared by construction.
    """
    def __init__(self, in_channels=3, feat_dim=96):
        super().__init__()

        # Stem: full resolution → H/2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # Layer 1: H/2 → H/2
        self.layer1 = nn.Sequential(
            ResidualBlock(32, 64, stride=1),
            ResidualBlock(64, 64, stride=1)
        )

        # Layer 2: H/2 → H/4
        self.layer2 = nn.Sequential(
            ResidualBlock(64, feat_dim, stride=2),
            ResidualBlock(feat_dim, feat_dim, stride=1)
        )

        # Output projection
        self.proj = nn.Conv2d(feat_dim, feat_dim, kernel_size=1)

    def forward(self, x):
        """
        x : [B, 3, H, W]
        Returns: [B, feat_dim, H/4, W/4]
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.proj(x)


# =============================================================================
# Physical Parameter Estimator
# =============================================================================
class PhysicalParameterEstimator(nn.Module):
    """
    Regresses B (background light) and β (attenuation coefficient)
    from the encoded feature map via global average pooling + MLP.

    B    : [B, 3]  — one value per RGB channel, in (0, 1)
    beta : [B, 1]  — positive scalar (via softplus)
    """
    def __init__(self, feat_dim=96):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp  = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 4)   # 3 for B (RGB) + 1 for β
        )

    def forward(self, feat):
        """
        feat : [B, feat_dim, H, W]
        Returns: B_val [B, 3], beta_val [B, 1]
        """
        pooled = self.pool(feat).view(feat.size(0), -1)   # [B, feat_dim]
        params = self.mlp(pooled)                          # [B, 4]

        B_val    = torch.sigmoid(params[:, 0:3])           # [B, 3], in (0,1)
        beta_val = F.softplus(params[:, 3:4])              # [B, 1], > 0

        return B_val, beta_val


# =============================================================================
# Combined Encoder (encoder + physical estimator in one call)
# =============================================================================
class EncoderWithPhysics(nn.Module):
    """
    Wraps SharedFeatureEncoder + PhysicalParameterEstimator.
    
    forward(I_L, I_R) returns:
      F_L   : [B, feat_dim, H/4, W/4]
      F_R   : [B, feat_dim, H/4, W/4]
      B_val : [B, 3]
      beta  : [B, 1]

    The physical parameters are estimated from F_L (the reference view).
    """
    def __init__(self, feat_dim=96):
        super().__init__()
        self.encoder  = SharedFeatureEncoder(feat_dim=feat_dim)
        self.physics  = PhysicalParameterEstimator(feat_dim=feat_dim)

    def forward(self, img_l, img_r):
        F_L = self.encoder(img_l)
        F_R = self.encoder(img_r)                  # shared weights
        B_val, beta_val = self.physics(F_L)        # estimated from left view
        return F_L, F_R, B_val, beta_val


# =============================================================================
# Quick test
# =============================================================================
if __name__ == '__main__':
    print("=== Testing encoder.py ===\n")
    B, H, W = 1, 256, 256

    model = EncoderWithPhysics(feat_dim=96)
    img_l = torch.rand(B, 3, H, W)
    img_r = torch.rand(B, 3, H, W)

    F_L, F_R, B_val, beta_val = model(img_l, img_r)

    print(f"F_L   shape: {F_L.shape}")     # [1, 96, 64, 64]
    print(f"F_R   shape: {F_R.shape}")     # [1, 96, 64, 64]
    print(f"B_val shape: {B_val.shape}")   # [1, 3]
    print(f"beta  shape: {beta_val.shape}")# [1, 1]
    print(f"B_val (sample): {B_val}")
    print(f"beta  (sample): {beta_val}")
    print("\nEncoder test passed!")
