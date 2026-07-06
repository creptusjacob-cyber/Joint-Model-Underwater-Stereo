import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from joint_model import JointUnderwaterStereo
from losses import joint_loss, EnhancementLoss
from dataset import UWStereoDataset

def parse_args():
    parser = argparse.ArgumentParser(description="Train Joint Model (UIE + Stereo)")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to UWStereo dataset root')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lambda_disp', type=float, default=0.1, help='Weight for disparity loss')
    parser.add_argument('--mu_phy', type=float, default=0.05, help='Weight for physical loss')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save models')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Initialize Dataset and DataLoader
    print("Loading dataset...")
    train_dataset = UWStereoDataset(root_dir=args.data_dir, image_size=(256, 256), is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    print(f"Dataset loaded: {len(train_dataset)} images.")
    
    # Initialize Model
    model = JointUnderwaterStereo(max_disp=192).to(device)
    
    # Initialize Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # Loss component for enhancement (contains VGG which should be moved to device)
    enh_loss_fn = EnhancementLoss(lambda_p=0.1).to(device)
    
    # Training Loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_enh = 0.0
        total_disp = 0.0
        total_phy = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            left_raw = batch['left_raw'].to(device)
            right_raw = batch['right_raw'].to(device)
            left_gt = batch['left_gt'].to(device)
            disp_gt = batch['disp_gt'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            enhanced_l, enhanced_r, disp_preds, B_val, beta_val, coarse_disp = model(left_raw, right_raw)
            pred_disp = disp_preds[-1] # Final refined disparity
            
            # Compute loss
            losses = joint_loss(
                enhanced_l=enhanced_l,
                gt_l=left_gt,
                pred_disp=pred_disp,
                gt_disp=disp_gt,
                B_val=B_val,
                beta_val=beta_val,
                raw_l=left_raw,
                lambda_disp=args.lambda_disp,
                mu_phy=args.mu_phy,
                enh_loss_fn=enh_loss_fn
            )
            
            loss = losses['total']
            
            # Backward and optimize
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients in ConvGRU
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Logging
            total_loss += loss.item()
            total_enh += losses['l_enh'].item()
            total_disp += losses['l_disp'].item()
            total_phy += losses['l_phy'].item()
            
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'enh': f"{losses['l_enh'].item():.4f}",
                'disp': f"{losses['l_disp'].item():.4f}"
            })
            
        # Epoch summary
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch}/{args.epochs}] Avg Loss: {avg_loss:.4f} | "
              f"Enh: {total_enh/len(train_loader):.4f} | "
              f"Disp: {total_disp/len(train_loader):.4f} | "
              f"Phy: {total_phy/len(train_loader):.4f}")
              
        # Save checkpoint
        if epoch % 5 == 0 or epoch == args.epochs:
            ckpt_path = os.path.join(args.save_dir, f"joint_model_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss
            }, ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")

if __name__ == '__main__':
    main()
