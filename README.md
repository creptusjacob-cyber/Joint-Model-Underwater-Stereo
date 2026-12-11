# Joint Underwater Image Restoration and Stereo Depth Estimation

Research internship at the **Ocean University of China** (Qingdao), May to September 2026.
Créptus Jacob GONDJE DACKA, engineering student in computer science at Polytech Nantes.

## The problem

### Why underwater depth is hard

Underwater robots (inspection of pipelines, cables and hulls, coral reef monitoring) need to
perceive their surroundings in 3D. **Stereo vision** is a cheap and compact way to do it: two
cameras side by side see the same point at slightly different positions, and this shift
(the **disparity**) gives the distance. To compute it, the algorithm must find, for each pixel
of the left image, the matching pixel in the right image.

Under water, this matching breaks down. Water **absorbs** light (red disappears first, so images
turn blue-green) and **scatters** it (a veil of haze covers the scene). Contrast and texture,
the very cues that matching relies on, are lost.

### Why restoration and depth are linked

Underwater image formation is commonly described by the Koschmieder model:

```
I(x) = J(x) · T(x) + B · (1 − T(x)),     T(x) = exp(−β · d(x))
```

- `I` is the observed image, `J` the clean scene;
- `B` is the ambient water light, `β` the attenuation coefficient;
- `d` is the distance to the camera.

The degradation **depends on the depth `d`**. Restoring the image needs to know the depth,
and estimating depth is easier on a restored image: the two problems are coupled.

### Research question

> Does optimizing image restoration and stereo matching **jointly**, in a single network linked
> by this physical model, give better underwater depth than running them **one after the
> other**?

## What I did

1. **Sequential baseline**: PA-Diff (diffusion-based underwater restoration) followed by
   IGEV-Stereo (disparity estimation), evaluated on UWStereo.
2. **Joint model** (`PA-Diff/joint_model/`): a single 16.6M-parameter network in four blocks,
   linked by the Koschmieder model.
3. **Training and evaluation** on the lab GPU server (50 epochs on UWStereo, 29,568 stereo
   pairs with exact disparity).

### Joint model architecture

| Block | File | Role |
|---|---|---|
| 1 | `encoder.py` | Shared encoder, estimates the water parameters `B` and `β` |
| 2 | `cost_volume.py` | Stereo cost volume, coarse disparity and confidence |
| 3 | `diffusion_unet.py`, `conditioning.py` | Restoration U-Net conditioned on disparity (FiLM) |
| 4 | `refinement_head.py` | Iterative disparity refinement (ConvGRU, IGEV-style) |

Loss: `L = L_enh + 0.1 · L_disp + 0.05 · L_phy`

- `L_enh`: restoration loss (restored image vs. target image);
- `L_disp`: disparity error (EPE) vs. ground truth;
- `L_phy`: physical consistency, the restored image is re-degraded with the Koschmieder model
  (estimated `B`, `β`) and compared to the raw input.

## Results and what explains them

### 1. Restoring first makes depth worse

IGEV-Stereo on 5 UWStereo coral pairs, mean EPE (End-Point Error, in pixels, lower is better):

| IGEV-Stereo input | Clean | Degraded | Restored by PA-Diff |
|---|---|---|---|
| EPE | 0.63 | 0.67 | **0.98** |

![Sequential pipeline](docs/figures/uwscene_sequentiel.jpg)

**Why.** PA-Diff strongly changes colors and textures, sometimes beyond what the degradation
requires, and it restores each view **independently**: the changes are not always consistent
between the left and right images. IGEV-Stereo relies precisely on the two views looking alike,
so restoration "in the blind" hurts matching (+50 % EPE). This is the motivation for the joint
approach: restoration should be guided by stereo geometry.

### 2. The joint model learns depth, but not restoration

Joint model, epoch 50:

| Metric | Value |
|---|---|
| EPE, 200 pairs | 1.89 px |
| EPE, 1000 coral pairs | 2.60 px |
| UCIQE (raw → restored) | 53.97 → 53.86 |
| UIQM (raw → restored) | 12.82 → 13.18 |

![Joint model, qualitative results](docs/figures/joint_qualitatif.jpg)

**Depth:** the disparity maps recover the scene structure (starfish, pipe, ship hull), with
blurrier edges than the ground truth. The disparity loss drops from about 4 to 2 pixels.

**Restoration:** the image metrics barely move, and the "restored" image is visually identical to
the raw one. The network learned an **identity function**.

![Training losses](docs/figures/joint_pertes.png)

**Why the identity function.** Two mechanisms push the network to copy its input:

1. **No clean reference.** UWStereo gives exact disparity but no clean version of the images.
   The training script therefore used the **raw image itself as the target** of `L_enh`. The
   easiest way to minimize it is to output the input.
2. **β learned at 0.** With `β = 0`, the transmission `T = 1` everywhere, and `L_phy` reduces
   to `‖restored − raw‖`: it also rewards copying the input.

Both image losses converge to the same trivial solution, which is why they fall to almost zero
within a few epochs on the curve above.

### Other limits found in the analysis

| Limit | Consequence |
|---|---|
| Trained on all 29,568 pairs, including the 2,956 official test pairs | Reported EPE is optimistic, not a measure of generalization |
| Evaluation on the first pairs in alphabetical order | The 1000 evaluated pairs all come from the *coral* scene |
| 1280×720 images resized to 256×256 | Images distorted, ground-truth disparity not rescaled |
| No stereo-only network trained in the same conditions | A 2 px EPE cannot be read as a gain or a loss |

So the research question is **not answered yet**: the joint model never really restored images,
and there is no fair stereo-only baseline to compare with.

### Fixes and next steps

- `dataset.py` now builds a **pseudo ground truth** (auto-contrast and color enhancement)
  instead of using the raw image as target;
- bound `β` to a physically plausible range;
- pre-train restoration on a dataset with clean references (UIEB) or on synthetically degraded
  clean images;
- respect the official train/test split, keep the aspect ratio and rescale the disparity;
- train a stereo-only network in the same conditions as a baseline.

## Repository layout

```
PA-Diff/              PA-Diff (Apache 2.0) + my experiments
  joint_model/        Joint model: training, evaluation, metrics (my code)
IGEV/                 IGEV-Stereo (MIT)
docs/figures/         Figures used in this README
```

## Quick start

```bash
cd PA-Diff/joint_model
conda create -n joint_model python=3.10 && conda activate joint_model
pip install -r requirements.txt

python train_joint.py --data_dir /path/to/UWStereo --epochs 50 --batch_size 4
python run_evaluation.py --data_dir /path/to/UWStereo \
       --checkpoint checkpoints/joint_model_epoch_50.pth --max_images 1000
```

Datasets and trained weights are not included (size).

## Credits

- [IGEV-Stereo](https://github.com/gangweix/IGEV), Xu et al., CVPR 2023 (MIT license)
- [PA-Diff](https://arxiv.org/abs/2403.01497), physics-aware diffusion for underwater image
  enhancement (Apache 2.0 license)
- UWStereo dataset, Ocean University of China
- Supervision: Liu Yimei, Ocean University of China
