"""
refinement_head.py — Stereo Refinement Head

Takes the enhanced images (Ê_L, Ê_R) and runs IGEV's iterative
GRU-based update to produce the final high-accuracy disparity map D.

This adapts IGEV's update operator (BasicMultiUpdateBlock) and context
encoder. The refinement starts from the coarse disparity and refines
it over several GRU iterations.

Ref: ARCHITECTURE_IMPLEMENTATION.md — Block 4
     IGEV-Stereo/core/update.py  — BasicMultiUpdateBlock (source)
     IGEV-Stereo/core/geometry.py — Combined_Geo_Encoding_Volume (source)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Add IGEV to path to reuse its modules directly
IGEV_PATH = os.path.join(
    os.path.dirname(__file__), '..', '..', 'IGEV', 'IGEV-Stereo'
)
if IGEV_PATH not in sys.path:
    sys.path.insert(0, IGEV_PATH)


# =============================================================================
# Context Encoder (for GRU hidden state initialization)
# =============================================================================
class ContextEncoder(nn.Module):
    """
    Encodes the enhanced left image into hidden and input states
    for the ConvGRU update block.
    Output dims must match IGEV's hidden_dims convention.
    """
    def __init__(self, hidden_dim=128, context_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1   = nn.BatchNorm2d(64)

        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Project to (net, inp) pair for GRU
        self.net_conv = nn.Conv2d(128, hidden_dim, 3, padding=1)
        self.inp_conv = nn.Conv2d(128, context_dim, 3, padding=1)

    def forward(self, img):
        """img : [B, 3, H, W] — enhanced image in [0,1]"""
        x = F.relu(self.bn1(self.conv1(img)))
        x = self.layer1(x)
        x = self.layer2(x)

        net = torch.tanh(self.net_conv(x))   # [B, hidden_dim, H/8, W/8]
        inp = torch.relu(self.inp_conv(x))   # [B, context_dim, H/8, W/8]
        return net, inp


# =============================================================================
# Lightweight GRU Update Block (simplified from IGEV's BasicMultiUpdateBlock)
# =============================================================================
class ConvGRU(nn.Module):
    def __init__(self, hidden_dim, input_dim, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.convz = nn.Conv2d(hidden_dim + input_dim, hidden_dim, kernel_size, padding=pad)
        self.convr = nn.Conv2d(hidden_dim + input_dim, hidden_dim, kernel_size, padding=pad)
        self.convq = nn.Conv2d(hidden_dim + input_dim, hidden_dim, kernel_size, padding=pad)

    def forward(self, h, x):
        hx = torch.cat([h, x], dim=1)
        z  = torch.sigmoid(self.convz(hx))
        r  = torch.sigmoid(self.convr(hx))
        q  = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        return (1 - z) * h + z * q


class MotionEncoder(nn.Module):
    """Encodes disparity and correlation features into a single motion feature."""
    def __init__(self, corr_channels=32, hidden_dim=128):
        super().__init__()
        self.conv_corr = nn.Sequential(
            nn.Conv2d(corr_channels, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.conv_disp = nn.Sequential(
            nn.Conv2d(1, 32, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.merge = nn.Conv2d(64 + 32, hidden_dim - 1, 3, padding=1)

    def forward(self, disp, corr):
        f_corr = self.conv_corr(corr)
        f_disp = self.conv_disp(disp)
        merged = F.relu(self.merge(torch.cat([f_corr, f_disp], dim=1)))
        return torch.cat([merged, disp], dim=1)   # concat disp back for skip


class DispHead(nn.Module):
    def __init__(self, input_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, 3, padding=1)
        )

    def forward(self, x):
        return self.conv(x)


# =============================================================================
# Correlation Lookup on enhanced features (simplified)
# =============================================================================
def simple_correlation(fea_l, fea_r, disp, radius=4):
    """
    For each pixel in fea_l, look up fea_r at disp ± radius shifts.
    fea_l, fea_r : [B, C, H, W]
    disp         : [B, 1, H, W]
    Returns      : [B, 2*radius+1, H, W]
    """
    B, C, H, W = fea_l.shape
    corr_list = []
    for r in range(-radius, radius + 1):
        shift = disp.squeeze(1).long() + r          # [B, H, W]
        shift = shift.clamp(0, W - 1)
        # gather fea_r at shifted horizontal positions
        idx = shift.unsqueeze(1).expand(-1, C, -1, -1)   # [B, C, H, W]
        fea_r_shifted = torch.gather(fea_r, 3, idx)
        corr = (fea_l * fea_r_shifted).mean(dim=1, keepdim=True)
        corr_list.append(corr)
    return torch.cat(corr_list, dim=1)   # [B, 2*radius+1, H, W]


# =============================================================================
# Refinement Head
# =============================================================================
class StereoRefinementHead(nn.Module):
    """
    Iterative GRU-based disparity refinement on enhanced images.
    
    forward(enhanced_l, enhanced_r, coarse_disp, iters) returns:
      disp_preds : list of [B, 1, H, W] predictions (one per GRU iter)
      The last element is the final prediction D.
    """
    def __init__(self, hidden_dim=128, context_dim=128, corr_radius=4):
        super().__init__()
        self.corr_radius  = corr_radius
        self.corr_channels = 2 * corr_radius + 1

        # Context from enhanced left image
        self.ctx_encoder = ContextEncoder(hidden_dim, context_dim)

        # GRU update
        self.motion_encoder = MotionEncoder(self.corr_channels, hidden_dim)
        self.gru = ConvGRU(hidden_dim, hidden_dim + context_dim)
        self.disp_head = DispHead(hidden_dim)

        # Simple conv to downsample enhanced images to H/8 for feature matching
        self.feat_conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

    def forward(self, enhanced_l, enhanced_r, coarse_disp, iters=12):
        """
        enhanced_l, enhanced_r : [B, 3, H, W] in [0, 1]
        coarse_disp             : [B, 1, H, W]
        iters                   : number of GRU refinement iterations
        Returns: list of [B, 1, H, W] disparity predictions
        """
        B, _, H, W = enhanced_l.shape

        # Downscale features for correlation (H/8 × W/8)
        feat_l = self.feat_conv(enhanced_l)   # [B, 64, H/8, W/8]
        feat_r = self.feat_conv(enhanced_r)

        # Context from enhanced left
        net, inp = self.ctx_encoder(enhanced_l)   # [B, hidden, H/8, W/8]

        # Downsample coarse disparity to H/8 for refinement
        scale = 1.0 / 8.0
        disp = F.interpolate(coarse_disp, scale_factor=scale, mode='bilinear', align_corners=False) * scale

        disp_preds = []

        for _ in range(iters):
            disp = disp.detach()

            # Correlation at current disparity estimate
            corr = simple_correlation(feat_l, feat_r, disp, self.corr_radius)   # [B, 2r+1, H/8, W/8]

            # Motion encoding
            motion = self.motion_encoder(disp, corr)   # [B, hidden_dim, H/8, W/8]

            # GRU update
            net = self.gru(net, torch.cat([motion, inp], dim=1))

            # Disparity delta
            delta_disp = self.disp_head(net)
            disp = disp + delta_disp

            # Upsample to full resolution for output
            disp_up = F.interpolate(disp / scale, size=(H, W), mode='bilinear', align_corners=False)
            disp_preds.append(disp_up)

        return disp_preds   # last element = final D


# =============================================================================
# Quick test
# =============================================================================
if __name__ == '__main__':
    print("=== Testing refinement_head.py ===\n")

    B, H, W = 1, 256, 256
    enhanced_l   = torch.rand(B, 3, H, W)
    enhanced_r   = torch.rand(B, 3, H, W)
    coarse_disp  = torch.rand(B, 1, H, W) * 50

    model = StereoRefinementHead(hidden_dim=128, context_dim=128, corr_radius=4)

    preds = model(enhanced_l, enhanced_r, coarse_disp, iters=4)

    print(f"Number of predictions: {len(preds)}")
    print(f"Final disparity shape: {preds[-1].shape}")   # [1, 1, 256, 256]
    print(f"Disp range: [{preds[-1].min().item():.2f}, {preds[-1].max().item():.2f}]")
    print("\nRefinement head test passed!")
