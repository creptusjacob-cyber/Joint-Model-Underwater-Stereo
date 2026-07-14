# Joint Underwater Stereo Model (PA-Diff + IGEV)

**Author:** Créptus Jacob GONDJE DACKA (Polytech Nantes)  
**Supervisor:** Prof. Liu Yimei  
**Institution:** Ocean University of China (OUC)  
**Year:** 2026  

This repository contains the official implementation of a novel physical model-guided joint architecture for underwater image enhancement and stereo depth estimation.

## Architecture
The framework natively fuses the generative power of Diffusion Models (PA-Diff) with the geometric accuracy of stereo matching (IGEV) in a single end-to-end pipeline. 

It contains 5 core components:
1. `encoder.py`: Shared feature extraction and estimation of water physical coefficients ($B, \beta$).
2. `cost_volume.py`: Group-wise correlation volume to estimate raw disparity.
3. `diffusion_unet.py` & `conditioning.py`: The restoration network utilizing a FiLMLayer guided by the disparity map.
4. `refinement_head.py`: A ConvGRU based on IGEV to refine sub-pixel disparity over 12 iterations.
5. `losses.py`: The joint loss functions encompassing $L_{enh}$, $L_{disp}$, and the unsupervised physical consistency loss $L_{phy}$.

## Installation
Create a Python environment and install the dependencies:
```bash
conda create -n joint_model python=3.10
conda activate joint_model
pip install -r requirements.txt
```

## Dataset Preparation
The model relies on the UWStereo Dataset. Ensure your data directory matches the structure defined in `dataset.py`.

## Training
To train the joint model from scratch:
```bash
python train_joint.py --data_dir /path/to/uwstereo --epochs 50 --batch_size 2
```

## Inference
To test the model on the first image of the dataset and visualize the physical re-degradation, enhanced image, and colored disparity map:
```bash
python test_joint.py
```

## Future Work
- Pre-training IGEV on SceneFlow.
- Pre-training the UNet on UIEB.
- Cluster scale-up for 500+ epochs.
- Implementation of the iterative Langevin reverse diffusion.
