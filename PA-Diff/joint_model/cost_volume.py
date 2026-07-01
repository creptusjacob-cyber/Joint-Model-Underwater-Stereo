"""
cost_volume.py — Stereo Cost Volume (Coarse Disparity + Confidence)

Builds a group-wise correlation volume from F_L and F_R.
This is adapted from IGEV's Combined Geometry Encoding Volume concept,
simplified to output:
  - coarse_disp : [B, 1, H, W]  — soft-argmax disparity at 1/4 scale, upsampled to H/W
  - confidence  : [B, 1, H, W]  — per-pixel certainty in [0, 1]

The coarse disparity is intentionally imprecise — it is only used as
a conditioning signal for the diffusion U-Net.

Ref: ARCHITECTURE_IMPLEMENTATION.md — Block 2
     IGEV-Stereo/core/igev_stereo.py — hourglass + build_gwc_volume (source)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Group-Wise Correlation (adapted from IGEV's build_gwc_volume)
# =============================================================================
def build_gwc_volume(fea_l, fea_r, max_disp, num_groups):
    """
    Build a group-wise correlation volume.
    fea_l, fea_r : [B, C, H, W]
    max_disp     : int — maximum disparity shift (at feature resolution)
    num_groups   : int — number of channel groups
    Returns      : [B, num_groups, max_disp, H, W]
    """
    B, C, H, W = fea_l.shape
    assert C % num_groups == 0, "Channels must be divisible by num_groups"
    channels_per_group = C // num_groups

    volume = fea_l.new_zeros([B, num_groups, max_disp, H, W])

    for d in range(max_disp):
        if d > 0:
            volume[:, :, d, :, d:] = (
                fea_l[:, :, :, d:].view(B, num_groups, channels_per_group, H, W - d) *
                fea_r[:, :, :, :-d].view(B, num_groups, channels_per_group, H, W - d)
            ).mean(dim=2)
        else:
            volume[:, :, d, :, :] = (
                fea_l.view(B, num_groups, channels_per_group, H, W) *
                fea_r.view(B, num_groups, channels_per_group, H, W)
            ).mean(dim=2)

    return volume.contiguous()


# =============================================================================
# Hourglass 3D (adapted from IGEV's hourglass)
# =============================================================================
class Hourglass3D(nn.Module):
    """
    3D convolution hourglass to regularize the cost volume.
    in_channels: number of groups (default 8)
    """
    def __init__(self, in_channels=8):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv3d(in_channels, in_channels * 2, 3, stride=2, padding=1),
            nn.BatchNorm3d(in_channels * 2),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels * 4, 3, stride=2, padding=1),
            nn.BatchNorm3d(in_channels * 4),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(in_channels * 4, in_channels * 2, 4, stride=2, padding=1),
            nn.BatchNorm3d(in_channels * 2),
            nn.ReLU(inplace=True)
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(in_channels * 2, in_channels, 4, stride=2, padding=1),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        u2 = self.up2(d2) + d1
        u1 = self.up1(u2) + x
        return u1


# =============================================================================
# Stereo Cost Volume Module
# =============================================================================
class StereoCostVolume(nn.Module):
    """
    Takes F_L and F_R (feature maps at 1/4 resolution).
    Returns:
      coarse_disp : [B, 1, H_orig, W_orig]  — upsampled to input resolution
      confidence  : [B, 1, H_orig, W_orig]  — upsampled to input resolution

    Parameters:
      feat_dim  : number of feature channels (must match encoder output)
      max_disp  : maximum disparity at FULL image resolution
      num_groups: groups for group-wise correlation
    """
    def __init__(self, feat_dim=96, max_disp=192, num_groups=8):
        super().__init__()
        # Feature maps are at 1/4 resolution → scale max_disp
        self.max_disp_scaled = max_disp // 4
        self.num_groups      = num_groups

        # Compress channels to num_groups for correlation
        self.compress = nn.Conv2d(feat_dim, num_groups * 4, kernel_size=1)

        # Hourglass regularization
        self.hourglass = Hourglass3D(in_channels=num_groups)

        # Output classifier: cost volume → 1 channel
        self.classifier = nn.Conv3d(num_groups, 1, 3, padding=1)

        # Confidence estimator from cost volume probabilities
        self.conf_head = nn.Sequential(
            nn.Conv2d(self.max_disp_scaled, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, F_L, F_R, orig_size):
        """
        F_L, F_R   : [B, feat_dim, H/4, W/4]
        orig_size  : (H, W) of the original input image
        Returns:
          coarse_disp : [B, 1, H, W]
          confidence  : [B, 1, H, W]
        """
        # Compress to num_groups channels
        fea_l = self.compress(F_L)   # [B, num_groups*4, H/4, W/4]
        fea_r = self.compress(F_R)

        # Reduce to num_groups for correlation (avg over groups of 4)
        B, C, H, W = fea_l.shape
        fea_l = fea_l.view(B, self.num_groups, C // self.num_groups, H, W).mean(2)  # [B, G, H, W]
        fea_r = fea_r.view(B, self.num_groups, C // self.num_groups, H, W).mean(2)

        # Build correlation volume: [B, num_groups, max_disp_scaled, H, W]
        volume = build_gwc_volume(fea_l, fea_r, self.max_disp_scaled, self.num_groups)

        # 3D hourglass regularization
        volume = self.hourglass(volume)

        # Aggregate to 1 channel and squeeze: [B, max_disp_scaled, H, W]
        cost = self.classifier(volume).squeeze(1)

        # Soft-argmax disparity
        prob = F.softmax(cost, dim=1)   # [B, max_disp_scaled, H, W]
        disp_idx = torch.arange(
            self.max_disp_scaled, dtype=torch.float32, device=F_L.device
        ).view(1, -1, 1, 1)
        # Disparity in original resolution units (×4 scale back)
        coarse_disp = (prob * disp_idx).sum(dim=1, keepdim=True) * 4.0   # [B, 1, H/4, W/4]

        # Confidence from max probability
        confidence = self.conf_head(cost)   # [B, 1, H/4, W/4]

        # Upsample to original resolution
        coarse_disp = F.interpolate(coarse_disp, size=orig_size, mode='bilinear', align_corners=False)
        confidence  = F.interpolate(confidence,  size=orig_size, mode='bilinear', align_corners=False)

        return coarse_disp, confidence


# =============================================================================
# Quick test
# =============================================================================
if __name__ == '__main__':
    print("=== Testing cost_volume.py ===\n")

    B, H, W = 1, 256, 256
    feat_dim = 96
    F_L = torch.rand(B, feat_dim, H // 4, W // 4)
    F_R = torch.rand(B, feat_dim, H // 4, W // 4)

    model = StereoCostVolume(feat_dim=feat_dim, max_disp=192, num_groups=8)

    coarse_disp, confidence = model(F_L, F_R, orig_size=(H, W))

    print(f"coarse_disp shape: {coarse_disp.shape}")   # [1, 1, 256, 256]
    print(f"confidence  shape: {confidence.shape}")    # [1, 1, 256, 256]
    print(f"disp range: [{coarse_disp.min().item():.2f}, {coarse_disp.max().item():.2f}]")
    print(f"conf range: [{confidence.min().item():.2f}, {confidence.max().item():.2f}]")
    print("\nCost volume test passed!")
