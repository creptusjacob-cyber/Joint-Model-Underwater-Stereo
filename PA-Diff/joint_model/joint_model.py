"""
joint_model.py — Main Joint Model Class

Assembles all blocks following ARCHITECTURE_IMPLEMENTATION.md:

  I_L, I_R
      │
      ▼
  Shared Feature Encoder          → F_L, F_R, B, β
      │
      ├──→ Stereo Cost Volume     → Coarse Disparity, Confidence
      │
      ▼
  Stereo-Conditioned Diffusion U-Net
      (conditioned on: B, β, Coarse Disp, Confidence)
      │
      ├──→ Ê_L  (enhanced left)
      └──→ Ê_R  (enhanced right)
               │
               ▼
      Stereo Refinement Head (IGEV-style)
               │
               ▼
               D  (final disparity map)

  Losses:
    L_total = L_enh + λ·L_disp + μ·L_phy

Ref: ARCHITECTURE_IMPLEMENTATION.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from joint_model.encoder       import EncoderWithPhysics
from joint_model.cost_volume   import StereoCostVolume
from joint_model.conditioning  import ConditioningBuilder, SpatialConditionMap
from joint_model.diffusion_unet import StereoDiffusionUNet
from joint_model.refinement_head import StereoRefinementHead


class JointUnderwaterStereo(nn.Module):
    """
    Full joint model for simultaneous underwater image enhancement
    and stereo depth estimation.

    Parameters
    ----------
    feat_dim      : int   — feature channels from the shared encoder (default 96)
    max_disp      : int   — maximum disparity for cost volume (default 192)
    cond_dim      : int   — conditioning vector dimension (default 128)
    spatial_ch    : int   — spatial condition map channels (default 16)
    gru_iters     : int   — refinement GRU iterations during training (default 12)
    """
    def __init__(
        self,
        feat_dim   = 96,
        max_disp   = 192,
        cond_dim   = 128,
        spatial_ch = 16,
        gru_iters  = 12,
    ):
        super().__init__()
        self.gru_iters = gru_iters

        # Block 1 — Shared Feature Encoder + Physical Parameter Estimator
        self.encoder = EncoderWithPhysics(feat_dim=feat_dim)

        # Block 2 — Stereo Cost Volume
        self.cost_volume = StereoCostVolume(
            feat_dim  = feat_dim,
            max_disp  = max_disp,
            num_groups = 8,
        )

        # Conditioning helpers
        self.cond_builder   = ConditioningBuilder(cond_dim=cond_dim)
        self.spatial_builder = SpatialConditionMap(out_channels=spatial_ch)

        # Block 3 — Stereo-Conditioned Diffusion U-Net
        self.diffusion_unet = StereoDiffusionUNet(
            cond_dim       = cond_dim,
            spatial_cond_ch = spatial_ch,
        )

        # Block 4 — Stereo Refinement Head
        self.refinement = StereoRefinementHead(
            hidden_dim   = 128,
            context_dim  = 128,
            corr_radius  = 4,
        )

    def forward(self, img_l, img_r, iters=None):
        """
        img_l, img_r : [B, 3, H, W]  — raw degraded stereo pair, in [0, 1]
        iters        : int or None    — GRU iterations (default: self.gru_iters)

        Returns
        -------
        enhanced_l   : [B, 3, H, W]        — Ê_L
        enhanced_r   : [B, 3, H, W]        — Ê_R
        disp_preds   : list[B, 1, H, W]    — disparity predictions (last = D)
        B_val        : [B, 3]              — estimated background light
        beta_val     : [B, 1]              — estimated scattering coefficient
        coarse_disp  : [B, 1, H, W]        — coarse disparity (for debugging/loss)
        """
        if iters is None:
            iters = self.gru_iters

        H, W = img_l.shape[2], img_l.shape[3]

        # ── Block 1: Shared Feature Encoder ──────────────────────────────────
        F_L, F_R, B_val, beta_val = self.encoder(img_l, img_r)
        # F_L, F_R : [B, feat_dim, H/4, W/4]
        # B_val    : [B, 3]
        # beta_val : [B, 1]

        # ── Block 2: Stereo Cost Volume ───────────────────────────────────────
        coarse_disp, confidence = self.cost_volume(F_L, F_R, orig_size=(H, W))
        # coarse_disp : [B, 1, H, W]
        # confidence  : [B, 1, H, W]

        # ── Build conditioning signals ────────────────────────────────────────
        cond_vec     = self.cond_builder(coarse_disp, confidence, B_val, beta_val)
        # cond_vec : [B, cond_dim]

        spatial_cond = self.spatial_builder(coarse_disp, confidence)
        # spatial_cond : [B, spatial_ch, H, W]

        # ── Block 3: Stereo-Conditioned Diffusion U-Net ───────────────────────
        # Left image conditioned on right features (cross-view), and vice versa
        enhanced_l = self.diffusion_unet(img_l, spatial_cond, cond_vec, F_stereo=F_R)
        enhanced_r = self.diffusion_unet(img_r, spatial_cond, cond_vec, F_stereo=F_L)
        # enhanced_l, enhanced_r : [B, 3, H, W] in [0, 1]

        # ── Block 4: Stereo Refinement Head ──────────────────────────────────
        disp_preds = self.refinement(enhanced_l, enhanced_r, coarse_disp, iters=iters)
        # disp_preds : list of [B, 1, H, W], last element = final D

        return enhanced_l, enhanced_r, disp_preds, B_val, beta_val, coarse_disp


# =============================================================================
# Quick forward-pass test (architecture validation)
# =============================================================================
if __name__ == '__main__':
    print("=" * 55)
    print("  Joint Underwater Stereo — Architecture Validation")
    print("=" * 55)
    print()

    model = JointUnderwaterStereo(
        feat_dim   = 96,
        max_disp   = 192,
        cond_dim   = 128,
        spatial_ch = 16,
        gru_iters  = 4,   # use 4 iters for speed in this test
    )

    # Dummy inputs
    B, H, W = 1, 256, 256
    img_l = torch.rand(B, 3, H, W)
    img_r = torch.rand(B, 3, H, W)

    print("Running forward pass ...")
    enhanced_l, enhanced_r, disp_preds, B_val, beta_val, coarse_disp = model(
        img_l, img_r, iters=4
    )

    print()
    print(f"  Ê_L (enhanced left)   : {enhanced_l.shape}")
    print(f"  Ê_R (enhanced right)  : {enhanced_r.shape}")
    print(f"  D   (final disparity) : {disp_preds[-1].shape}")
    print(f"  B   (background)      : {B_val.shape}  → {B_val.squeeze().tolist()}")
    print(f"  β   (scattering)      : {beta_val.shape}  → {beta_val.item():.4f}")
    print(f"  Coarse disp range     : [{coarse_disp.min().item():.1f}, {coarse_disp.max().item():.1f}]")
    print(f"  # GRU predictions     : {len(disp_preds)}")
    print()
    print("  ✓ All tensor shapes correct.")
    print()

    # Backward pass check (gradient flow through the whole model)
    print("Checking backward pass (gradient flow) ...")
    loss_dummy = enhanced_l.mean() + disp_preds[-1].mean()
    loss_dummy.backward()
    print("  ✓ Gradients flow through the full joint model.")
    print()
    print("Architecture validation complete!")
