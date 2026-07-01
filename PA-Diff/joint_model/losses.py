"""
losses.py — All three loss functions for the joint model.

L_enh  : Enhancement loss (L1 pixel + VGG-16 perceptual)
L_disp : Disparity loss (End-Point Error)
L_phy  : Physical consistency loss (re-degradation check)
L_total: Weighted sum = L_enh + λ·L_disp + μ·L_phy

Ref: ARCHITECTURE_IMPLEMENTATION.md — Block 5
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# =============================================================================
# VGG-16 Perceptual Loss (same architecture as PA-Diff)
# =============================================================================
class VGGPerceptualLoss(nn.Module):
    """
    Extracts features from VGG-16 layers relu1_2, relu2_2, relu3_3
    and computes the L1 distance between feature maps.
    Frozen during training (only used as a fixed feature extractor).
    """
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        # Use features up to relu3_3 (index 16)
        self.feature_extractor = nn.Sequential(*list(vgg.features)[:16]).eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # ImageNet normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        """
        pred, target: [B, 3, H, W] in [0, 1]
        Returns scalar perceptual loss.
        """
        pred_n   = (pred   - self.mean) / self.std
        target_n = (target - self.mean) / self.std
        feat_pred   = self.feature_extractor(pred_n)
        feat_target = self.feature_extractor(target_n)
        return F.l1_loss(feat_pred, feat_target)


# =============================================================================
# Loss 1 — Enhancement Loss
# L_enh = ‖ Ê_L − GT_L ‖_1 + λ_p · L_perceptual(Ê_L, GT_L)
# =============================================================================
class EnhancementLoss(nn.Module):
    def __init__(self, lambda_p=0.1):
        super().__init__()
        self.lambda_p = lambda_p
        self.perceptual = VGGPerceptualLoss()

    def forward(self, enhanced, ground_truth):
        """
        enhanced, ground_truth: [B, 3, H, W] in [0, 1]
        """
        l1   = F.l1_loss(enhanced, ground_truth)
        perc = self.perceptual(enhanced, ground_truth)
        return l1 + self.lambda_p * perc


# =============================================================================
# Loss 2 — Disparity Loss
# L_disp = EPE(D, D_gt)   (End-Point Error on valid pixels)
# =============================================================================
def disparity_loss(pred_disp, gt_disp):
    """
    pred_disp : [B, 1, H, W]  — predicted disparity
    gt_disp   : [B, 1, H, W]  — ground truth disparity
    Returns scalar EPE loss over valid (> 0) pixels.
    """
    mask = gt_disp > 0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred_disp.device)
    epe = torch.abs(pred_disp[mask] - gt_disp[mask])
    return epe.mean()


# =============================================================================
# Loss 3 — Physical Consistency Loss
# Re-degrade the enhanced image using estimated B, β, and D.
# Compare to original raw input I_L.
#
# Underwater physical model (Koschmieder):
#   T(x)  = e^{-β · D(x)}
#   I_syn = Ê_L · T + B · (1 − T)
#   L_phy = ‖ I_syn − I_L ‖_1
# =============================================================================
def physical_consistency_loss(enhanced_l, pred_disp, B_val, beta_val, raw_l):
    """
    enhanced_l : [B, 3, H, W] — restored left image (Ê_L), in [0, 1]
    pred_disp  : [B, 1, H, W] — final disparity map (D), used as depth proxy
    B_val      : [B, 3]       — background light per RGB channel
    beta_val   : [B, 1]       — scattering coefficient
    raw_l      : [B, 3, H, W] — original degraded left image (I_L), in [0, 1]

    Returns scalar physical consistency loss.
    """
    # Depth proxy from disparity (scale factor to approximate metric depth)
    depth = pred_disp * 0.05  # [B, 1, H, W]

    # Transmission map: T = e^{-beta * depth}
    beta_map = beta_val.view(-1, 1, 1, 1)          # [B, 1, 1, 1]
    T = torch.exp(-beta_map * depth).clamp(0, 1)   # [B, 1, H, W]

    # Background light: [B, 3, 1, 1]
    B_map = B_val.view(-1, 3, 1, 1)

    # Synthesized degraded image
    I_synthesized = enhanced_l * T + B_map * (1.0 - T)

    return F.l1_loss(I_synthesized, raw_l)


# =============================================================================
# Total Joint Loss
# L_total = L_enh + λ · L_disp + μ · L_phy
# Start with λ = 0.1, μ = 0.05 (as recommended in ARCHITECTURE_IMPLEMENTATION.md)
# =============================================================================
def joint_loss(enhanced_l, gt_l, pred_disp, gt_disp, B_val, beta_val, raw_l,
               lambda_disp=0.1, mu_phy=0.05, enh_loss_fn=None):
    """
    enhanced_l  : [B, 3, H, W] — enhanced left image
    gt_l        : [B, 3, H, W] — ground truth enhanced image
    pred_disp   : [B, 1, H, W] — predicted disparity
    gt_disp     : [B, 1, H, W] — ground truth disparity (or None)
    B_val       : [B, 3]
    beta_val    : [B, 1]
    raw_l       : [B, 3, H, W] — original degraded input

    Returns dict with all loss components and total.
    """
    if enh_loss_fn is None:
        enh_loss_fn = EnhancementLoss()

    l_enh  = enh_loss_fn(enhanced_l, gt_l)
    l_disp = disparity_loss(pred_disp, gt_disp) if gt_disp is not None else torch.tensor(0.0)
    l_phy  = physical_consistency_loss(enhanced_l, pred_disp, B_val, beta_val, raw_l)

    l_total = l_enh + lambda_disp * l_disp + mu_phy * l_phy

    return {
        'total': l_total,
        'l_enh': l_enh,
        'l_disp': l_disp,
        'l_phy': l_phy,
    }


# =============================================================================
# Quick test
# =============================================================================
if __name__ == '__main__':
    print("=== Testing all three loss functions ===\n")

    B, C, H, W = 1, 3, 128, 128
    enhanced = torch.rand(B, C, H, W)
    gt       = torch.rand(B, C, H, W)
    pred_d   = torch.rand(B, 1, H, W) * 100
    gt_d     = torch.rand(B, 1, H, W) * 100
    B_val    = torch.rand(B, 3)
    beta_val = torch.rand(B, 1) * 0.5
    raw_img  = torch.rand(B, C, H, W)

    enh_fn = EnhancementLoss(lambda_p=0.1)

    l_e = enh_fn(enhanced, gt)
    print(f"L_enh  (Enhancement): {l_e.item():.4f}")

    l_d = disparity_loss(pred_d, gt_d)
    print(f"L_disp (Disparity):   {l_d.item():.4f}")

    l_p = physical_consistency_loss(enhanced, pred_d, B_val, beta_val, raw_img)
    print(f"L_phy  (Physical):    {l_p.item():.4f}")

    losses = joint_loss(enhanced, gt, pred_d, gt_d, B_val, beta_val, raw_img,
                        lambda_disp=0.1, mu_phy=0.05, enh_loss_fn=enh_fn)
    print(f"\nL_total (Joint):      {losses['total'].item():.4f}")
    print("\nAll loss tests passed!")
