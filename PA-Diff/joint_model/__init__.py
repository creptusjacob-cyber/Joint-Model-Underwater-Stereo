"""
joint_model — Joint Underwater Stereo Enhancement & Depth Estimation

Public API:
  JointUnderwaterStereo  : the full joint model (use this in train/evaluate scripts)
  joint_loss             : combined loss function (L_enh + λ·L_disp + μ·L_phy)
  EnhancementLoss        : standalone enhancement loss (L1 + VGG perceptual)
  disparity_loss         : standalone EPE disparity loss
  physical_consistency_loss : standalone physical re-degradation loss
"""

from joint_model.joint_model   import JointUnderwaterStereo
from joint_model.losses        import (
    joint_loss,
    EnhancementLoss,
    disparity_loss,
    physical_consistency_loss,
)
from joint_model.encoder        import EncoderWithPhysics
from joint_model.cost_volume    import StereoCostVolume
from joint_model.conditioning   import ConditioningBuilder, SpatialConditionMap, FiLMLayer
from joint_model.diffusion_unet import StereoDiffusionUNet
from joint_model.refinement_head import StereoRefinementHead

__all__ = [
    'JointUnderwaterStereo',
    'joint_loss',
    'EnhancementLoss',
    'disparity_loss',
    'physical_consistency_loss',
    'EncoderWithPhysics',
    'StereoCostVolume',
    'ConditioningBuilder',
    'SpatialConditionMap',
    'FiLMLayer',
    'StereoDiffusionUNet',
    'StereoRefinementHead',
]
