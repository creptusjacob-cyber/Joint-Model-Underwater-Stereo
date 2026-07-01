"""
conditioning.py — Conditioning Vector Construction and Injection

Builds the condition vector c from:
  c = concat(B, β, Coarse Disparity, Confidence Map)

And provides FiLM (Feature-wise Linear Modulation) layers to inject c
into the diffusion U-Net at each resolution level.

Ref: ARCHITECTURE_IMPLEMENTATION.md — Block 3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# FiLM (Feature-wise Linear Modulation)
# Injects a global conditioning vector into a spatial feature map.
#
# Given:
#   feat : [B, C, H, W]  — feature map from U-Net
#   cond : [B, cond_dim] — flat conditioning vector
#
# Produces:
#   feat' = γ(cond) * feat + β(cond)
#   where γ, β are learned linear projections from cond → C
# =============================================================================
class FiLMLayer(nn.Module):
    """
    Injects a conditioning vector into a spatial feature map via FiLM.
    This is placed at each resolution level inside the U-Net.
    """
    def __init__(self, feat_channels, cond_dim):
        super().__init__()
        self.gamma_fc = nn.Linear(cond_dim, feat_channels)
        self.beta_fc  = nn.Linear(cond_dim, feat_channels)

    def forward(self, feat, cond):
        """
        feat : [B, C, H, W]
        cond : [B, cond_dim]
        Returns modulated feat of same shape.
        """
        gamma = self.gamma_fc(cond).view(-1, feat.size(1), 1, 1) + 1.0  # scale around 1
        beta  = self.beta_fc(cond).view(-1, feat.size(1), 1, 1)
        return gamma * feat + beta


# =============================================================================
# Conditioning Vector Builder
# Takes all condition signals and fuses them into a single flat vector c.
# =============================================================================
class ConditioningBuilder(nn.Module):
    """
    Fuses spatial maps (coarse_disp, confidence) and scalar params (B, β)
    into a single flat conditioning vector of fixed dimension.

    Spatial maps are pooled globally before concatenation.
    Output: cond vector [B, cond_dim]
    """
    def __init__(self, cond_dim=128):
        super().__init__()
        self.cond_dim = cond_dim
        self.pool     = nn.AdaptiveAvgPool2d(1)

        # Map: 4 scalars from spatial + 3 (B) + 1 (beta) = 6 input channels
        # We pool the two spatial maps to get 2 scalars, giving 2+3+1 = 6
        self.mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, cond_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, coarse_disp, confidence, B_val, beta_val):
        """
        coarse_disp : [B, 1, H, W]
        confidence  : [B, 1, H, W]
        B_val       : [B, 3]
        beta_val    : [B, 1]
        Returns     : cond [B, cond_dim]
        """
        # Globally pool spatial signals → [B, 1]
        d_pooled = self.pool(coarse_disp).view(-1, 1)    # [B, 1]
        c_pooled = self.pool(confidence).view(-1, 1)     # [B, 1]

        # Concat everything: [B, 1+1+3+1] = [B, 6]
        cond_raw = torch.cat([d_pooled, c_pooled, B_val, beta_val], dim=1)

        return self.mlp(cond_raw)   # [B, cond_dim]


# =============================================================================
# Spatial Condition Map Builder
# Projects coarse_disp + confidence into a spatial feature map
# that can be concatenated channel-wise with the U-Net input.
# =============================================================================
class SpatialConditionMap(nn.Module):
    """
    Produces a spatial conditioning map from coarse_disp and confidence.
    The map is concatenated with the U-Net input at full resolution.

    Output: [B, out_channels, H, W]
    """
    def __init__(self, out_channels=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1),       # 2 = disp + conf
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, coarse_disp, confidence):
        """
        coarse_disp, confidence : [B, 1, H, W]
        Returns                 : [B, out_channels, H, W]
        """
        x = torch.cat([coarse_disp, confidence], dim=1)   # [B, 2, H, W]
        return self.conv(x)


# =============================================================================
# Quick test
# =============================================================================
if __name__ == '__main__':
    print("=== Testing conditioning.py ===\n")

    B, H, W = 2, 256, 256
    coarse_disp = torch.rand(B, 1, H, W) * 100
    confidence  = torch.rand(B, 1, H, W)
    B_val       = torch.rand(B, 3)
    beta_val    = torch.rand(B, 1) * 0.5

    # Test conditioning builder
    builder = ConditioningBuilder(cond_dim=128)
    cond = builder(coarse_disp, confidence, B_val, beta_val)
    print(f"Conditioning vector shape: {cond.shape}")     # [2, 128]

    # Test FiLM injection
    feat = torch.rand(B, 64, H // 4, W // 4)
    film = FiLMLayer(feat_channels=64, cond_dim=128)
    feat_modulated = film(feat, cond)
    print(f"FiLM output shape: {feat_modulated.shape}")   # [2, 64, 64, 64]

    # Test spatial condition map
    spatial = SpatialConditionMap(out_channels=16)
    cond_map = spatial(coarse_disp, confidence)
    print(f"Spatial cond map shape: {cond_map.shape}")    # [2, 16, 256, 256]

    print("\nConditioning tests passed!")
