"""
run_evaluation.py — Evaluate joint model outputs with Non-Reference metrics.

Usage:
    python run_evaluation.py \
        --data_dir /path/to/UWStereo/test \
        --checkpoint checkpoints/joint_model_epoch_50.pth

No OpenCV dependency — uses only numpy, PIL, and torch.
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

from joint_model import JointUnderwaterStereo
from dataset import UWStereoDataset
from eval_metrics import get_uciqe, get_uiqm


# ── Helpers ──────────────────────────────────────────────────────────────────

def tensor_to_rgb_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a [1, 3, H, W] float tensor in [0, 1] → uint8 RGB numpy array.
    """
    img = tensor.squeeze(0).cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)
    return img  # Already RGB — no conversion needed


def calculate_epe(pred_disp: torch.Tensor, gt_disp: torch.Tensor) -> float:
    """End-Point Error on valid (> 0) pixels."""
    mask = gt_disp > 0
    if mask.sum() == 0:
        return 0.0
    return torch.abs(pred_disp[mask] - gt_disp[mask]).mean().item()


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Joint Model with Non-Reference Metrics (UCIQE / UIQM)")
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to UWStereo test dataset root')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint .pth')
    parser.add_argument('--save_images', action='store_true',
                        help='If set, save enhanced images to ./eval_output/')
    parser.add_argument('--max_images', type=int, default=200,
                        help='Max number of images to evaluate (default: 200)')
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Device ───────────────────────────────────────────────────────────
    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available()
        else 'cpu')
    print(f"Device : {device}")

    # ── Dataset & Model ─────────────────────────────────────────────────
    test_dataset = UWStereoDataset(
        root_dir=args.data_dir, image_size=(256, 256), is_train=False)
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=2)

    model = JointUnderwaterStereo(max_disp=192).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Checkpoint loaded: {args.checkpoint}")
    print(f"Images to evaluate: {len(test_loader)}\n")

    # ── Optional output directory ────────────────────────────────────────
    if args.save_images:
        os.makedirs("eval_output", exist_ok=True)

    # ── Accumulators ─────────────────────────────────────────────────────
    raw_uciqe_list, enh_uciqe_list = [], []
    raw_uiqm_list,  enh_uiqm_list  = [], []
    epe_list = []

    # ── Inference loop ───────────────────────────────────────────────────
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
            left_raw  = batch['left_raw'].to(device)
            right_raw = batch['right_raw'].to(device)
            disp_gt   = batch['disp_gt'].to(device)

            # Forward pass
            enhanced_l, enhanced_r, disp_preds, B_val, beta_val, coarse_disp = \
                model(left_raw, right_raw)
            pred_disp = disp_preds[-1]

            # ── Convert tensors → RGB numpy for NR metrics ───────────
            raw_rgb = tensor_to_rgb_numpy(left_raw)
            enh_rgb = tensor_to_rgb_numpy(enhanced_l)

            # ── Compute NR metrics ───────────────────────────────────
            raw_uciqe_list.append(get_uciqe(raw_rgb))
            enh_uciqe_list.append(get_uciqe(enh_rgb))

            raw_uiqm_list.append(get_uiqm(raw_rgb))
            enh_uiqm_list.append(get_uiqm(enh_rgb))

            # ── Disparity EPE ────────────────────────────────────────
            epe = calculate_epe(pred_disp, disp_gt)
            if epe > 0:
                epe_list.append(epe)

            # ── Optionally save enhanced images ──────────────────────
            if args.save_images:
                Image.fromarray(raw_rgb).save(f"eval_output/raw_{idx:04d}.png")
                Image.fromarray(enh_rgb).save(f"eval_output/enh_{idx:04d}.png")

            # ── Stop early if we reached max_images ──────────────────
            if idx + 1 >= args.max_images:
                print(f"\n  Reached --max_images={args.max_images}, stopping.")
                break

    # ── Compute Averages ─────────────────────────────────────────────────
    avg_raw_uciqe = np.mean(raw_uciqe_list)
    avg_enh_uciqe = np.mean(enh_uciqe_list)
    avg_raw_uiqm  = np.mean(raw_uiqm_list)
    avg_enh_uiqm  = np.mean(enh_uiqm_list)
    avg_epe       = np.mean(epe_list) if epe_list else 0.0

    delta_uciqe = avg_enh_uciqe - avg_raw_uciqe
    delta_uiqm  = avg_enh_uiqm  - avg_raw_uiqm

    # ── Print Summary Table ──────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("      NON-REFERENCE EVALUATION RESULTS (Joint Model)")
    print("=" * 62)
    print(f"  {'Metric':<12} {'Raw Input':>12} {'Enhanced':>12} {'Delta':>12}")
    print("-" * 62)
    print(f"  {'UCIQE':<12} {avg_raw_uciqe:>12.4f} {avg_enh_uciqe:>12.4f} {delta_uciqe:>+12.4f}")
    print(f"  {'UIQM':<12} {avg_raw_uiqm:>12.4f} {avg_enh_uiqm:>12.4f} {delta_uiqm:>+12.4f}")
    print("-" * 62)
    print(f"  {'Avg EPE':<12} {avg_epe:>12.4f} px")
    print("=" * 62)

    # ── Interpretation ───────────────────────────────────────────────────
    print("\nInterpretation:")
    if delta_uciqe > 0:
        print(f"  UCIQE improved by {delta_uciqe:+.4f} -> colours are richer.")
    else:
        print(f"  UCIQE unchanged ({delta_uciqe:+.4f}) -> identity function confirmed.")

    if delta_uiqm > 0:
        print(f"  UIQM improved by {delta_uiqm:+.4f} -> sharpness/contrast improved.")
    else:
        print(f"  UIQM unchanged ({delta_uiqm:+.4f}) -> no perceptual improvement.")

    print(f"  Average EPE: {avg_epe:.4f} pixels (lower is better).")
    print()


if __name__ == '__main__':
    main()
