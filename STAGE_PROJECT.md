# Internship Project — Underwater Stereo Vision

## Identity
- **Intern:** Creptus Jacob Gondje Dacka
- **Supervisor:** Prof. Liu Yimei
- **Institution:** Ocean University of China (OUC)
- **Duration:** approximately 3 months
- **Date:** June-July 2026

---

## Core Objective
Develop an original model that simultaneously performs:
1. **Underwater Image Enhancement (UIE)**
2. **Stereo Disparity Estimation** for 3D depth reconstruction

Research hypothesis:

**Joint optimization of UIE and stereo matching yields better results than separate sequential approaches.**

---

## Scientific Problem

Underwater images suffer from:
- color distortion (red/orange absorption)
- light scattering by particles
- low visibility due to exponential attenuation

These degradations reduce the accuracy of stereo matching algorithms. The research direction is to improve disparity estimation by optimizing both enhancement and depth estimation tasks together in an end-to-end architecture.

---

## Studied Foundations

### PA-Diff
- physics-aware diffusion model for UIE
- based on the Koschmieder underwater imaging model
- three cooperative branches: PPG, INR, PDT

### IGEV-Stereo
- stereo network using a **Combined Geometry Encoding Volume**
- iterative disparity refinement strategy (ConvGRU)

### UWStereo Dataset (Newly Identified)
- Large synthetic dataset (29,568 stereo pairs)
- Provides **dense Ground Truth (GT) disparity maps** for underwater scenes
- Crucial for quantitative evaluation (EPE) of the joint model.

---

## Technical Achievements

### Phase 1: Sequential Baseline (Completed)
- MacBook Air M5 (Apple Silicon) environment configured (PyTorch 2.8 MPS)
- Prepared UIEB dataset and completed PA-Diff training (100,000 iterations).
- Restored 1,086 images from the `shanhu` dataset using PA-Diff.
- Evaluated IGEV disparity estimation on both raw and restored `shanhu` images.

### Phase 2: Joint Model Implementation (Completed)
- Designed and coded the **Joint Model Architecture** from scratch (`PA-Diff/joint_model/`):
  - **Block 1:** Shared Feature Encoder (Visual features + Physics B, β)
  - **Block 2:** Stereo Cost Volume (Coarse disparity & confidence)
  - **Block 3:** Stereo-Conditioned Diffusion U-Net (Cross-view fusion & FiLM)
  - **Block 4:** Stereo Refinement Head (Iterative ConvGRU)
- Implemented **Joint Losses**: Enhancement, Disparity (EPE), and Physical Consistency (Koschmieder).
- Forward and backward passes locally validated.
- Initialized clean Git repository and pushed to GitHub: `creptusjacob-cyber/Joint-Model-Underwater-Stereo`.

---

## Progress Status

### Completed
- [x] Deep study of PA-Diff and IGEV architectures
- [x] Sequential pipeline baseline (PA-Diff → IGEV)
- [x] End-to-end Joint Model code implementation
- [x] Joint losses implementation
- [x] Project version control (GitHub)

### To do (Next Steps on GPU Server)
- [ ] Write `train_joint.py` and `evaluate_joint.py`
- [ ] Transfer code to University GPU Server
- [ ] Download and configure UWStereo dataset for training
- [ ] Train the joint model and tune hyperparameters (λ=0.1, μ=0.05)
- [ ] Evaluate EPE and visual results against the sequential baseline
- [ ] Write final internship report

---

## Metrics
- **PSNR:** higher is better (Visual quality)
- **SSIM:** closer to 1 is better (Structural similarity)
- **EPE (End-Point Error):** lower is better (Depth accuracy)

---

*Complementary document to the main summary.*
