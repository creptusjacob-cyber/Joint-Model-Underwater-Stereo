import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import math

from joint_model import JointUnderwaterStereo
from dataset import UWStereoDataset

def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    PIXEL_MAX = 1.0
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

def calculate_epe(pred_disp, gt_disp):
    mask = gt_disp > 0
    if mask.sum() == 0:
        return 0.0
    epe = torch.abs(pred_disp[mask] - gt_disp[mask])
    return epe.mean().item()

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Joint Model")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to UWStereo test dataset root')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint .pth')
    return parser.parse_args()

def main():
    args = parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    test_dataset = UWStereoDataset(root_dir=args.data_dir, image_size=(256, 256), is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    # Load model
    model = JointUnderwaterStereo(max_disp=192).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully.")
    
    total_psnr = 0.0
    total_epe = 0.0
    valid_epe_count = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            left_raw = batch['left_raw'].to(device)
            right_raw = batch['right_raw'].to(device)
            left_gt = batch['left_gt'].to(device)
            disp_gt = batch['disp_gt'].to(device)
            
            # Forward pass
            enhanced_l, enhanced_r, disp_preds, B_val, beta_val, coarse_disp = model(left_raw, right_raw)
            pred_disp = disp_preds[-1]
            
            # Metrics
            psnr = calculate_psnr(enhanced_l, left_gt)
            total_psnr += psnr
            
            epe = calculate_epe(pred_disp, disp_gt)
            if epe > 0:
                total_epe += epe
                valid_epe_count += 1
                
    avg_psnr = total_psnr / len(test_loader)
    avg_epe = total_epe / valid_epe_count if valid_epe_count > 0 else 0.0
    
    print("\n=== Evaluation Results ===")
    print(f"Average PSNR : {avg_psnr:.2f} dB")
    print(f"Average EPE  : {avg_epe:.4f} pixels")

if __name__ == '__main__':
    main()
