# Joint Model Architecture — Implementation Guide

**Based on supervisor's diagram | Author: Creptus Jacob Gondje Dacka**

---

## Overview

The joint model takes two degraded underwater stereo images as input and simultaneously produces two enhanced images and one accurate disparity map. All components are trained end-to-end with three complementary losses.

```
Input:  I_L, I_R  (degraded stereo pair)
Output: Ê_L, Ê_R  (enhanced stereo pair)
        D          (final disparity map)
```

---

## Block 1 — Shared Feature Encoder

### What it does
A single encoder processes both I_L and I_R using shared weights. This means the same set of learned parameters extracts features from both the left and right views. The encoder serves two purposes simultaneously: extracting visual features for the diffusion branch, and estimating physical parameters B and β for the conditioning branch.

### Physical parameters extracted
- **B** (background light): the global ambient light scattered by water particles, spatially uniform
- **β** (attenuation coefficient): controls how fast light attenuates with depth, wavelength-dependent

These come from the underwater physical model:
```
I(x) = J(x) · e^{−β·D(x)} + B · (1 − e^{−β·D(x)})
```

### Implementation notes
- Inspired by BidNet's weight-shared encoder
- Can reuse the encoder architecture from PA-Diff or SeaDiff's PPEM
- Input: I_L and I_R concatenated or processed in parallel with shared weights
- Output: F_L (left feature map), F_R (right feature map), B (scalar per channel), β (scalar per channel)

### Files to create or modify
```
joint_model/encoder.py   ← shared encoder + physical parameter estimator
```

---

## Block 2 — Stereo Cost Volume

### What it does
The left and right feature maps F_L and F_R are used to build a stereo cost volume. This volume measures the similarity between left and right features at every possible disparity shift. From this volume, the model produces a coarse disparity estimate and a confidence map.

### Two outputs
- **Coarse Disparity**: a first rough estimate of depth per pixel, not yet refined
- **Confidence Map**: a per-pixel score in [0,1] indicating how certain the model is about the disparity at each location. Low confidence areas (turbid water, textureless regions) will receive more attention during the diffusion enhancement step.

### Implementation notes
- Directly reuse the Combined Geometry Encoding Volume from IGEV
- The coarse disparity is intentionally imprecise — it is only used as a conditioning signal
- The confidence map is key: it tells the diffusion U-Net where to focus its restoration effort

### Files to create or modify
```
joint_model/cost_volume.py   ← adapted from IGEV's geometry encoding volume
```

---

## Block 3 — Stereo-Conditioned Diffusion U-Net

### What it does
This is the core of the model. A diffusion U-Net restores both underwater images simultaneously, conditioned on three sources of information: the physical parameters B and β, the coarse disparity and confidence map, and the original feature maps F_L and F_R.

### Conditioning vector
```
c = concat(B, β, Coarse Disparity, Confidence Map)
```

This vector is injected into the U-Net at each resolution level, typically via cross-attention or feature-wise linear modulation (FiLM).

### Why this conditioning matters
- B and β tell the model exactly how the scene was degraded physically — it can invert the degradation precisely
- The coarse disparity tells the model the depth of each pixel — deeper pixels are more degraded and need stronger correction
- The confidence map tells the model which areas are uncertain and need more diffusion steps to restore

### Two outputs
- **Ê_L**: restored left image
- **Ê_R**: restored right image

### Implementation notes
- Based on PA-Diff's PDT branch (diffusion transformer)
- The U-Net takes F_L and F_R as inputs, not the raw images
- The conditioning vector c replaces the physics prior used in PA-Diff
- Use DDIM sampling (10 steps) for speed during training validation
- The stereo information from F_R helps restore F_L and vice versa, similar to BidNet's STM

### Files to create or modify
```
joint_model/diffusion_unet.py   ← conditioned diffusion U-Net
joint_model/conditioning.py     ← conditioning vector construction and injection
```

---

## Block 4 — Stereo Refinement Head

### What it does
Takes the two enhanced images Ê_L and Ê_R and produces the final high-quality disparity map D. This step exists because stereo matching is significantly more accurate on clean enhanced images than on degraded ones — textures and edges are sharper, making pixel correspondences easier to find.

### Implementation notes
- Reuse IGEV's iterative update module as the refinement head
- Input: Ê_L and Ê_R (both enhanced)
- Output: D (final disparity map, same resolution as input)
- This is where IGEV's iterative refinement runs, starting from the coarse disparity

### Files to create or modify
```
joint_model/refinement_head.py   ← adapted from IGEV's update operator
```

---

## Block 5 — Loss Functions

### Loss 1 — Enhancement Loss
Measures the pixel-level and perceptual difference between the enhanced left image and the ground truth.

```
L_enh = ‖ Ê_L − GT_L ‖_1 + λ_p · L_perceptual(Ê_L, GT_L)
```

Where L_perceptual uses VGG-16 features (same as PA-Diff).

### Loss 2 — Disparity Loss
Measures the error between the predicted disparity map and the ground truth disparity.

```
L_disp = EPE(D, D_gt)
```

EPE = End-Point Error, the average absolute difference in pixels between predicted and ground truth disparity.

### Loss 3 — Physical Consistency Loss
This is the most original loss. The enhanced images Ê_L and Ê_R are re-degraded using the physical model and the estimated B and β, and the result is compared to the original input I_L. This forces the model to produce enhancements that are physically coherent with the degradation process.

```
T = e^{−β · D}
I_L_synthesized = Ê_L · T + B · (1 − T)
L_phy = ‖ I_L_synthesized − I_L ‖_1
```

### Total Loss
```
L_total = L_enh + λ · L_disp + μ · L_phy
```

Lambda and mu are hyperparameters to tune. Start with λ = 0.1 and μ = 0.05, then adjust based on validation results.

### Files to create or modify
```
joint_model/losses.py   ← all three loss functions
```

---

## Full Data Flow Summary

```
I_L, I_R
    │
    ▼
Shared Feature Encoder
    ├── F_L, F_R  (visual features)
    └── B, β      (physical parameters)
         │
    ┌────┘
    │    ▼
    │  Stereo Cost Volume (F_L, F_R)
    │    └── Coarse Disparity + Confidence
    │              │
    ▼              ▼
Stereo-Conditioned Diffusion U-Net
    condition c = B + β + Coarse Disp + Confidence
    inputs = F_L, F_R
    outputs:
    ├── Ê_L  (enhanced left)
    └── Ê_R  (enhanced right)
         │
    ┌────┘
    │    ▼
    │  Stereo Refinement Head (Ê_L, Ê_R)
    │    └── D  (final disparity)
    │
    ├── L_disp  = EPE(D, D_gt)
    ├── L_enh   = ‖ Ê_L − GT_L ‖ + perceptual
    └── L_phy   = ‖ re-degrade(Ê_L, B, β, D) − I_L ‖

L_total = L_enh + λ·L_disp + μ·L_phy
```

---

## File Structure to Create

```
~/PA-Diff/
└── joint_model/
    ├── __init__.py
    ├── joint_model.py        ← main model class, assembles all blocks
    ├── encoder.py            ← shared feature encoder + B, β estimator
    ├── cost_volume.py        ← stereo cost volume (from IGEV)
    ├── diffusion_unet.py     ← stereo-conditioned diffusion U-Net
    ├── conditioning.py       ← builds and injects condition vector c
    ├── refinement_head.py    ← stereo refinement head (from IGEV)
    └── losses.py             ← L_enh, L_disp, L_phy, L_total

train_joint.py                ← training script for the joint model
evaluate_joint.py             ← evaluation and comparison with baseline
```

---

## Implementation Order

Work in this order to build and test incrementally:

1. `losses.py` — write and test all three losses independently first
2. `encoder.py` — start with a simple ResNet encoder, add physical estimator
3. `cost_volume.py` — copy from IGEV, adapt inputs
4. `refinement_head.py` — copy from IGEV update operator
5. `diffusion_unet.py` — adapt PA-Diff U-Net, add conditioning
6. `conditioning.py` — build the condition vector injection mechanism
7. `joint_model.py` — assemble everything, test forward pass
8. `train_joint.py` — training loop with all three losses
9. `evaluate_joint.py` — compare against sequential pipeline baseline

---

## Key Questions to Clarify with Supervisor

Before starting implementation, confirm the following:

- Does she have ground truth disparity maps for haixing and dayawan, or do we use IGEV outputs as pseudo-GT?
- Should Ê_R also be supervised with a ground truth, or only Ê_L?
- What resolution should the joint model process — 256×256 like PA-Diff, or higher?
- Should we use the full IGEV iterative refinement (32 iterations) or a lightweight version?
- What value of lambda and mu does she recommend for the loss weighting?

---

*Last updated: June 2025*
