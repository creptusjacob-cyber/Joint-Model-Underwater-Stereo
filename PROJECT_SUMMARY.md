# Underwater Binocular Stereo Vision

## Intern Project Summary

**Intern:** Creptus Jacob Gondje Dacka

**Supervisor:** Prof. Liu Yimei

**Institution:** Ocean University of China (OUC)

**Duration:** ~3 months

**Date:** June 2025

---

## Project Overview

This project investigates whether joint optimization of underwater image enhancement and stereo disparity estimation can improve 3D depth recovery in underwater binocular stereo vision.

Two main goals:
1. Underwater Image Enhancement (UIE) to remove color distortion, scattering, and low contrast.
2. Stereo Disparity Estimation to compute dense depth maps from underwater stereo image pairs.

The central research question is whether enhancing underwater images before or during stereo matching improves disparity accuracy.

---

## Studied Papers

### Paper 1 — PA-Diff
**"Learning A Physical-aware Diffusion Model for Underwater Image Enhancement"**

PA-Diff is a diffusion model guided by physical underwater image formation priors. It is based on the Koschmieder physical model:

```text
I^c(x) = J^c(x) · T^c(x) + (1 − T^c(x)) · B^c
```

Where:
- `I^c(x)` — observed degraded underwater image
- `J^c(x)` — clean scene radiance (recovered image)
- `T^c(x)` — transmission map
- `B^c` — background light

Architecture:
- PPG Branch — estimates transmission and background light using dynamic convolutions
- INR Branch — encodes the image as a continuous function through an MLP with positional encoding
- PDT Branch — physics-aware diffusion transformer with PA-SA, PPU, and GM-FFN modules

Loss:

```text
L_total = L_diffusion + λ1 · L_PPG + λ2 · L_INR
```

Reported results on LSUI:
- PSNR: 27.25 dB
- SSIM: 0.889
- LPIPS: 0.103

### Paper 2 — IGEV-Stereo
**"Iterative Geometry Encoding Volume for Stereo Matching"**

IGEV computes dense disparity from stereo image pairs with a richer geometry encoding volume and iterative disparity refinement.

Key innovations:
- Combined Geometry Encoding Volume for richer left-right cost reasoning
- Iterative update strategy that refines disparity progressively

Results include strong performance on SceneFlow, KITTI 2012, and KITTI 2015.

---

## Repository Structure

### `PA-Diff/`
- `config/underwater.json` — training configuration
- `model/ddpm_trans_modules/diffusion.py` — diffusion model
- `model/ddpm_trans_modules/style_transfer.py` — VGG perceptual loss patch for MPS
- `model/ddpm_trans_modules/unet.py` — UNet backbone
- `model/physical_model/INRB.py` — INR branch patch for MPS
- `train.py` — training script
- `infer.py` — inference script
- `experiments_train/Pa-Diff_260609_024251/checkpoint/I100000_E250_gen.pth` — final model weights

### `IGEV/IGEV-Stereo/`
- `demo_imgs.py` — inference script patched for MPS
- `pretrained_models/sceneflow/sceneflow.pth` — pretrained stereo model
- `uw-output/` — generated disparity maps

### `IGEV/uw-stereo-data/`
- `haixing/image00/` — left images (390 frames)
- `haixing/image01/` — right images (390 frames)
- `dayawan/rigs/camera1/` and `camera2/`

### `datasets/UIEB/`
- `train/` and `test/` datasets prepared at 256×256

---

## Environment

- Machine: MacBook Air M5 (Apple Silicon)
- GPU: MPS (Metal Performance Shaders)
- Python: 3.9
- PyTorch: 2.8
- OS: macOS

All CUDA code was patched to use device-agnostic `.to(device)` operations for MPS compatibility.

Patched files:
- `PA-Diff/model/base_model.py`
- `PA-Diff/model/ddpm_trans_modules/style_transfer.py`
- `PA-Diff/model/physical_model/INRB.py`
- `IGEV/IGEV-Stereo/demo_imgs.py`

---

## PA-Diff Training Results

Configuration:
```json
{
  "dataset": "UIEB",
  "batch_size": 2,
  "n_iter": 100000,
  "lr": 0.0001,
  "image_size": 256,
  "n_timestep": 2000
}
```

Training log highlights:
- Iteration 200: `l_pix` 0.111, `l_phy` 0.167, `l_nrn` 0.222
- Iteration 5,000: PSNR 9.47 dB
- Iteration 30,000: PSNR 13.03 dB
- Iteration 85,000: PSNR 14.50 dB
- Iteration 90,000: PSNR 17.90 dB
- Iteration 100,000: converged

Final checkpoint:
- `PA-Diff/experiments_train/Pa-Diff_260609_024251/checkpoint/I100000_E250_gen.pth`

---

## Progress Status

### Completed
- Study of PA-Diff and IGEV papers
- Full environment setup on MPS
- UIEB dataset prepared
- PA-Diff trained to 100k iterations
- IGEV tested on demo and underwater `haixing` dataset
- PA-Diff inference running on UIEB test set
- Three technical presentations delivered

### In progress
- PA-Diff inference evaluation (visual and metrics)
- Applying PA-Diff to `haixing`/`dayawan` underwater images

### Pending
- Phase 1: sequential pipeline baseline (PA-Diff → IGEV)
- Phase 2: joint optimization model
- Phase 3: feature sharing between PA-Diff and IGEV
- IGEV on `dayawan` dataset
- Final evaluation and comparison

---

## Roadmap

### Phase 1 — Sequential Pipeline

Degraded underwater stereo pair → PA-Diff → enhanced stereo images → IGEV → disparity map

Goal: test whether UIE improves disparity accuracy.

### Phase 2 — Joint Optimization Model

Train a combined model end-to-end with a loss such as:

```text
L_total = L_enhancement + λ · L_disparity
```

Planned files:
- `joint_model.py`
- `train_joint.py`
- `losses.py`
- `evaluate_joint.py`

### Phase 3 — Feature Sharing

Share encoder features between PA-Diff and IGEV for deeper joint reasoning.

---

## Key Commands

```bash
# Monitor training
cd PA-Diff
tail -f training_log.txt

# Run PA-Diff inference
python3 infer.py -c config/underwater.json

# Run IGEV on underwater data
cd ../IGEV/IGEV-Stereo
python3 demo_imgs.py --restore_ckpt pretrained_models/sceneflow/sceneflow.pth \
  --left_imgs "../uw-stereo-data/haixing/image00/*.png" \
  --right_imgs "../uw-stereo-data/haixing/image01/*.png"

# Check training process
ps aux | grep train.py | grep -v grep

# Keep Mac awake
caffeinate -i &
```

---

## Metrics Glossary

- PSNR: Peak Signal-to-Noise Ratio — higher is better
- SSIM: Structural Similarity Index — higher is better
- LPIPS: Learned Perceptual Image Patch Similarity — lower is better
- FID: Fréchet Inception Distance — lower is better
- EPE: End-Point Error for disparity — lower is better

---

## Meeting Notes

- Weekly meeting: Tuesday, 14:30
- Room: B235
- Collaborators: Zhang Weina, Zheng Xinxin
- Format: 10 minutes per person — paper and experiments update

---

*Last updated: June 2025*
