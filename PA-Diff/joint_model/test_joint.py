import os
import argparse
import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from joint_model import JointUnderwaterStereo
from dataset import UWStereoDataset

def colorize_disparity(disp_tensor):
    """
    Convertit un tenseur de disparité [1, H, W] en une image couleur (Heatmap).
    """
    disp = disp_tensor.squeeze().cpu().numpy()
    # Normalisation entre 0 et 1 pour la heatmap
    disp_norm = (disp - disp.min()) / (disp.max() - disp.min() + 1e-6)
    cmap = plt.get_cmap('magma') # magm, jet ou inferno donnent de bons rendus de profondeur
    disp_color = cmap(disp_norm)[..., :3] # RGBA -> RGB
    # Repasser en Tensor [3, H, W]
    return torch.from_numpy(disp_color).permute(2, 0, 1).float()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default="/data/creptusjacob/UWStereo_Dataset", help='Chemin du dataset')
    parser.add_argument('--ckpt', type=str, default="checkpoints/joint_model_epoch_50.pth", help='Chemin du poids sauvegardé')
    parser.add_argument('--out_dir', type=str, default=".", help='Dossier de sortie des images')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation du périphérique : {device}")

    # 1. Charger le Modèle
    print(f"Chargement du modèle depuis {args.ckpt}...")
    model = JointUnderwaterStereo(max_disp=192).to(device)
    
    # Chargement strict=False au cas où certaines couches ne matchent pas exactement
    checkpoint = torch.load(args.ckpt, map_location=device)
    
    # Si le checkpoint vient de DDP ou a été sauvegardé directement (optimizer vs state_dict)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    # 2. Charger 1 Image du Dataset
    print(f"Chargement du dataset depuis {args.data_dir}...")
    dataset = UWStereoDataset(root_dir=args.data_dir, image_size=(256, 256), is_train=False)
    
    # Prendre une image spécifique au dossier 'coral' (shanhu)
    sample_idx = 0
    for i, path in enumerate(dataset.left_files):
        if "coral" in path.lower() or "shanhu" in path.lower():
            sample_idx = i
            break
            
    sample = dataset[sample_idx]
    
    left_raw = sample['left_raw'].unsqueeze(0).to(device)  # [1, 3, H, W]
    right_raw = sample['right_raw'].unsqueeze(0).to(device) # [1, 3, H, W]
    disp_gt = sample['disp_gt'].unsqueeze(0).to(device)     # [1, 1, H, W]
    
    # 3. Lancer l'inférence
    print("Inférence en cours (PA-Diff + IGEV-Stereo)...")
    with torch.no_grad():
        # L'argument iters permet de raffiner, mettons 12 pour le test optimal
        enhanced_l, enhanced_r, disp_preds, B_val, beta_val, coarse_disp = model(left_raw, right_raw, iters=12)

    final_disp = disp_preds[-1] # La toute dernière prédiction (la plus précise)

    # 4. Calcul de l'image re-dégradée (Modèle Physique de Koschmieder)
    # I = J * t + B * (1 - t)  avec  t = exp(-beta * d)
    # B_val : [1, 3], beta_val : [1, 1], final_disp : [1, 1, H, W]
    
    B_map = B_val.unsqueeze(-1).unsqueeze(-1) # [1, 3, 1, 1]
    beta_map = beta_val.unsqueeze(-1).unsqueeze(-1) # [1, 1, 1, 1]
    
    # Approximation : la profondeur est inversement liée à la disparité, mais dans ce modèle conjoint,
    # la disparité est utilisée directement comme carte de profondeur normalisée pour l'atténuation.
    t_map = torch.exp(-beta_map * final_disp) # [1, 1, H, W]
    
    re_degraded = enhanced_l * t_map + B_map * (1 - t_map)
    re_degraded = torch.clamp(re_degraded, 0.0, 1.0)

    # 5. Sauvegarder les résultats visuels
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Coloriser les profondeurs
    colored_disp_pred = colorize_disparity(final_disp[0]).unsqueeze(0).to(device) # [1, 3, H, W]
    colored_disp_gt = colorize_disparity(disp_gt[0]).unsqueeze(0).to(device)     # [1, 3, H, W]
    
    # Créer une image composite des 5 états :
    # [Input | Re-Dégradée (Sale) | Restaurée (Propre) | Disp_GT | Disp_Pred]
    grid_img = torch.cat([left_raw, re_degraded, enhanced_l, colored_disp_gt, colored_disp_pred], dim=0) # [5, 3, H, W]
    
    # On met nrow=5 pour qu'elles soient toutes sur une seule ligne
    composite = vutils.make_grid(grid_img, nrow=5, padding=10, normalize=False)
    
    path_out = os.path.join(args.out_dir, "test_coral_comparison_5.png")
    vutils.save_image(composite, path_out)

    print(f"✅ Terminé ! Le résultat comparatif à 5 images est sauvegardé dans {args.out_dir}")
    print(f"Ordre : [Originale | Re-Dégradée | Restaurée | Disp_Vérité_Terrain | Disp_Prédite]")

if __name__ == '__main__':
    main()
