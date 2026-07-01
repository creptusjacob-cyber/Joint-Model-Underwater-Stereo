"""
run_stereo_eval.py
==================
Évaluation du pipeline séquentiel PA-Diff → IGEV-Stereo sur les images haixing.

Compare visuellement et quantitativement :
  - IGEV sur images ORIGINALES (dégradées)
  - IGEV sur images RESTAURÉES (PA-Diff)

Usage :
    cd "/Users/creptusjacob/Stage OUC/IGEV/IGEV-Stereo"
    python3 run_stereo_eval.py

Sorties dans :
    /Users/creptusjacob/Stage OUC/RESULTATS_PA-Diff/03_stereo_comparison/
"""

import sys
sys.path.append('core')

import glob
import numpy as np
import torch
import os
from pathlib import Path
from PIL import Image
from matplotlib import pyplot as plt
from igev_stereo import IGEVStereo
from utils.utils import InputPadder

# ==============================================================================
# CONFIG
# ==============================================================================
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
CHECKPOINT = './pretrained_models/sceneflow/sceneflow.pth'

# Images originales (dégradées)
LEFT_ORIG  = "/Users/creptusjacob/Stage OUC/IGEV/uw-stereo-data/haixing/image00"
RIGHT_ORIG = "/Users/creptusjacob/Stage OUC/IGEV/uw-stereo-data/haixing/image01"

# Images restaurées par PA-Diff (seulement les 3 premières ont été traitées)
LEFT_REST  = "/Users/creptusjacob/Stage OUC/IGEV/uw-stereo-data/haixing_restored/image00"

# Dossier de sortie
OUT_DIR = Path("/Users/creptusjacob/Stage OUC/RESULTATS_PA-Diff/03_stereo_comparison")

# ==============================================================================
# CHARGEMENT DU MODÈLE
# ==============================================================================
def load_igev_model():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3)
    parser.add_argument('--corr_levels',    type=int, default=2)
    parser.add_argument('--corr_radius',    type=int, default=4)
    parser.add_argument('--n_downsample',   type=int, default=2)
    parser.add_argument('--n_gru_layers',   type=int, default=3)
    parser.add_argument('--max_disp',       type=int, default=192)
    parser.add_argument('--mixed_precision', action='store_true', default=False)
    parser.add_argument('--precision_dtype', default='float32')
    args = parser.parse_args([])

    model = IGEVStereo(args)
    state_dict = torch.load(CHECKPOINT, map_location=DEVICE)
    clean_state = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state)
    model.to(DEVICE)
    model.eval()
    print(f"✅ IGEV chargé sur {DEVICE}")
    return model

# ==============================================================================
# INFÉRENCE SUR UNE PAIRE
# ==============================================================================
def infer_disparity(model, left_path, right_path):
    def load_img(p):
        img = np.array(Image.open(p).convert('RGB')).astype(np.uint8)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        return img[None].to(DEVICE)

    img1 = load_img(left_path)
    img2 = load_img(right_path)

    padder = InputPadder(img1.shape, divis_by=32)
    img1, img2 = padder.pad(img1, img2)

    with torch.no_grad():
        disp = model(img1, img2, iters=16, test_mode=True)
        disp = padder.unpad(disp)

    return disp.cpu().numpy().squeeze()

# ==============================================================================
# SAUVEGARDE D'UNE COMPARAISON CÔTE À CÔTE
# ==============================================================================
def save_comparison(img_left_path, disp_orig, disp_rest, out_path, name):
    """Génère une figure comparative 2x2 pour le rapport."""
    img_left = np.array(Image.open(img_left_path).convert('RGB'))

    # Image restaurée si disponible
    rest_path = Path(LEFT_REST) / Path(img_left_path).name
    if rest_path.exists():
        img_rest = np.array(Image.open(rest_path).convert('RGB'))
    else:
        img_rest = img_left

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f'Comparaison PA-Diff → IGEV\n{name}', fontsize=13, fontweight='bold')

    axes[0, 0].imshow(img_left)
    axes[0, 0].set_title('Image originale (dégradée)', fontsize=11)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(img_rest)
    axes[0, 1].set_title('Image restaurée (PA-Diff)', fontsize=11)
    axes[0, 1].axis('off')

    # Échelle commune pour la comparaison juste
    vmin = min(disp_orig.min(), disp_rest.min())
    vmax = max(disp_orig.max(), disp_rest.max())

    im1 = axes[1, 0].imshow(disp_orig, cmap='jet', vmin=vmin, vmax=vmax)
    axes[1, 0].set_title(f'Disparité (IGEV sur original)\nMax: {disp_orig.max():.1f}px', fontsize=11)
    axes[1, 0].axis('off')
    plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)

    im2 = axes[1, 1].imshow(disp_rest, cmap='jet', vmin=vmin, vmax=vmax)
    axes[1, 1].set_title(f'Disparité (IGEV sur restaurée)\nMax: {disp_rest.max():.1f}px', fontsize=11)
    axes[1, 1].axis('off')
    plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Sauvegardé : {out_path.name}")

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("=" * 60)
    print("Pipeline Séquentiel : PA-Diff → IGEV-Stereo")
    print("=" * 60)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Trouver les paires disponibles
    restored_files = sorted(glob.glob(str(Path(LEFT_REST) / "*.jpg")))
    if not restored_files:
        print(f"❌ Aucune image restaurée dans {LEFT_REST}")
        print("   Lance d'abord enhance_dataset.py depuis PA-Diff/")
        return

    print(f"\n{len(restored_files)} image(s) restaurée(s) trouvées\n")

    # Trouver les correspondants droite (image01)
    right_files = sorted(glob.glob(str(Path(RIGHT_ORIG) / "*.jpg")))

    # Charger IGEV une seule fois
    model = load_igev_model()

    results = []
    for i, left_rest_path in enumerate(restored_files):
        name = Path(left_rest_path).name
        print(f"\n[{i+1}/{len(restored_files)}] Traitement : {name}")

        # Trouver l'image originale correspondante
        left_orig_path = str(Path(LEFT_ORIG) / name)
        if not Path(left_orig_path).exists():
            print(f"  ⚠️  Image originale introuvable : {left_orig_path}")
            continue

        # Trouver la droite correspondante (même nom ou matching par index)
        if i < len(right_files):
            right_path = right_files[i]
        else:
            print(f"  ⚠️  Pas d'image droite correspondante")
            continue

        # Inférence sur original
        print(f"  → IGEV sur image originale...")
        disp_orig = infer_disparity(model, left_orig_path, right_path)

        # Inférence sur restaurée
        print(f"  → IGEV sur image restaurée...")
        disp_rest = infer_disparity(model, left_rest_path, right_path)

        # Sauvegarder les cartes de disparité individuellement
        stem = Path(name).stem
        plt.imsave(OUT_DIR / f"{stem}_disp_original.png",  disp_orig, cmap='jet')
        plt.imsave(OUT_DIR / f"{stem}_disp_restored.png",  disp_rest, cmap='jet')
        np.save(OUT_DIR / f"{stem}_disp_original.npy",  disp_orig)
        np.save(OUT_DIR / f"{stem}_disp_restored.npy",  disp_rest)

        # Figure comparative
        save_comparison(
            left_orig_path, disp_orig, disp_rest,
            OUT_DIR / f"{stem}_comparison.png", name
        )

        # Statistiques simples
        diff = np.abs(disp_rest - disp_orig)
        results.append({
            'image': name,
            'mean_disp_orig': float(disp_orig.mean()),
            'mean_disp_rest': float(disp_rest.mean()),
            'mean_abs_diff':  float(diff.mean()),
            'max_disp_orig':  float(disp_orig.max()),
            'max_disp_rest':  float(disp_rest.max()),
        })

    # Résumé
    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)
    print(f"{'Image':<40} {'Disp Orig':>10} {'Disp Rest':>10} {'|Δ| moyen':>10}")
    print("-" * 72)
    for r in results:
        print(f"{r['image'][:38]:<40} {r['mean_disp_orig']:>10.2f} {r['mean_disp_rest']:>10.2f} {r['mean_abs_diff']:>10.2f}")

    print(f"\n✅ Tous les résultats dans : {OUT_DIR}")
    print("   Ouvre les fichiers *_comparison.png pour le rapport !")

if __name__ == '__main__':
    main()
