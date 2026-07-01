# Internship Project — Underwater Stereo Vision

## Identity
- **Intern:** Creptus Jacob Gondje Dacka
- **Supervisor:** Prof. Liu Yimei
- **Institution:** Ocean University of China (OUC)
- **Duration:** approximately 3 months
- **Date:** June 2025

---

## Core Objective
Develop an original model that simultaneously performs:
1. **Underwater Image Enhancement (UIE)**
2. **Stereo Disparity Estimation** for 3D depth reconstruction

Research hypothesis:

**Joint optimization of UIE and stereo matching yields better results than separate approaches.**

---

## Scientific Problem

Underwater images suffer from:
- color distortion (red/orange absorption)
- light scattering by particles
- low visibility due to exponential attenuation

These degradations reduce the accuracy of stereo matching algorithms. The research direction is to improve disparity estimation by enhancing images first or by optimizing both tasks together.

---

## Studied Foundations

### PA-Diff
- physics-aware diffusion model for UIE
- based on the Koschmieder underwater imaging model
- three cooperative branches: PPG, INR, PDT
- total loss: `L_diffusion + λ1 · L_PPG + λ2 · L_INR`
- reported LSUI score: PSNR 27.25, SSIM 0.889

### IGEV-Stereo
- stereo network using a **Combined Geometry Encoding Volume**
- iterative disparity refinement strategy
- RAFT-inspired progressive optimization
- strong results on SceneFlow and KITTI

---

## Technical Achievements

### Environment
- MacBook Air M5 (Apple Silicon)
- PyTorch 2.8 with MPS backend
- converted all CUDA calls to `.to(device)`

Patched files:
- `PA-Diff/model/base_model.py`
- `PA-Diff/model/ddpm_trans_modules/style_transfer.py`
- `PA-Diff/model/physical_model/INRB.py`
- `IGEV/IGEV-Stereo/demo_imgs.py`

### PA-Diff Results
- UIEB dataset prepared (800 train, 90 test, 256×256)
- training completed at 100,000 iterations
- final checkpoint: `PA-Diff/experiments_train/Pa-Diff_260609_024251/checkpoint/I100000_E250_gen.pth`

### IGEV Results
- demo image tests successful
- generated 390 disparity maps on the `haixing` dataset
- processing speed ~1.67 s/image

---

## Progress

### Completed
- studied PA-Diff and IGEV deeply
- applied MPS compatibility patches
- prepared UIEB dataset
- trained PA-Diff
- tested IGEV on `haixing`

### In progress
- PA-Diff evaluation (PSNR / SSIM / visual)
- applying PA-Diff to `haixing` and `dayawan` images

### To do
- sequential pipeline PA-Diff → IGEV
- end-to-end joint model
- feature sharing between PA-Diff and IGEV
- tests on `dayawan` dataset

---

## Action Plan

1. build a sequential baseline pipeline
2. measure the enhancement impact on stereo EPE
3. design a joint model with combined loss
4. explore representation sharing

---

## Useful Commands

```bash
cd PA-Diff
python3 infer.py -c config/underwater.json

cd ../IGEV/IGEV-Stereo
python3 demo_imgs.py --restore_ckpt pretrained_models/sceneflow/sceneflow.pth \
  --left_imgs "../uw-stereo-data/haixing/image00/*.png" \
  --right_imgs "../uw-stereo-data/haixing/image01/*.png"
```

---

## Metrics
- PSNR: higher is better
- SSIM: closer to 1 is better
- LPIPS: lower is better
- EPE: lower is better

---

*Complementary document to the main summary.*
