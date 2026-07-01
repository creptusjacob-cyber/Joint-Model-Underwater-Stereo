"""
uwscene_epe_eval.py
====================
Évaluation quantitative EPE (End-Point Error) du pipeline séquentiel
PA-Diff → IGEV-Stereo sur le dataset UWScene (avec Ground Truth de disparité).

Compare :
  1. IGEV sur images synthétiques CLAIRES (upper bound)
  2. IGEV sur images sous-marines DÉGRADÉES (baseline brute)
  3. IGEV sur images RESTAURÉES par PA-Diff (notre pipeline)

Usage :
    cd "/Users/creptusjacob/Stage OUC/IGEV/IGEV-Stereo"
    python3 uwscene_epe_eval.py --scene coral --max_images 5

Sorties :
    RESULTATS_PA-Diff/04_uwscene_epe/
"""

import sys
sys.path.append('core')

import argparse
import glob
import re
import struct
import csv
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from matplotlib import pyplot as plt
from igev_stereo import IGEVStereo
from utils.utils import InputPadder

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
CHECKPOINT = './pretrained_models/sceneflow/sceneflow.pth'

UWSCENE_ROOT = Path("/Users/creptusjacob/Stage OUC/PA-Diff/underwater-stereo/uwstereo/UWScene")
PA_DIFF_ROOT = Path("/Users/creptusjacob/Stage OUC/PA-Diff")
OUT_DIR_BASE = Path("/Users/creptusjacob/Stage OUC/RESULTATS_PA-Diff/04_uwscene_epe")


# ==============================================================================
# LECTURE PFM (format ground truth de disparité)
# ==============================================================================
def read_pfm(filepath):
    """Lit un fichier .pfm et retourne un numpy array 2D."""
    with open(filepath, 'rb') as f:
        header = f.readline().decode().rstrip()
        assert header == 'Pf', f"Format PFM non supporté: {header}"
        dims = f.readline().decode().rstrip()
        W, H = map(int, dims.split())
        scale = float(f.readline().decode().rstrip())
        endian = '<' if scale < 0 else '>'
        data = np.fromfile(f, endian + 'f')
    data = data.reshape((H, W))
    data = np.flipud(data)  # PFM est stocké de bas en haut
    return data


# ==============================================================================
# CHARGEMENT IGEV
# ==============================================================================
def load_igev_model():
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
    return model


# ==============================================================================
# INFÉRENCE DISPARITÉ
# ==============================================================================
def infer_disparity(model, left_path, right_path):
    def load_img(p):
        img = np.array(Image.open(p).convert('RGB')).astype(np.uint8)
        t = torch.from_numpy(img).permute(2, 0, 1).float()
        return t[None].to(DEVICE)

    img1 = load_img(left_path)
    img2 = load_img(right_path)
    padder = InputPadder(img1.shape, divis_by=32)
    img1, img2 = padder.pad(img1, img2)
    with torch.no_grad():
        disp = model(img1, img2, iters=16, test_mode=True)
        disp = padder.unpad(disp)
    return disp.cpu().numpy().squeeze()


# ==============================================================================
# MÉTRIQUES EPE
# ==============================================================================
def compute_epe(pred_disp, gt_disp, max_disp=192):
    """
    End-Point Error (EPE) : erreur absolue moyenne sur les pixels valides.
    Aussi calculé : % de pixels avec erreur > 1px, 2px, 3px (D1 metric).
    """
    mask = (gt_disp > 0) & (gt_disp < max_disp) & np.isfinite(gt_disp)
    if mask.sum() == 0:
        return {'epe': float('nan'), 'd1': float('nan'), 'd3': float('nan')}

    error = np.abs(pred_disp[mask] - gt_disp[mask])
    epe   = float(error.mean())
    d1    = float((error > 1).mean() * 100)   # % pixels avec err > 1px
    d3    = float((error > 3).mean() * 100)   # % pixels avec err > 3px

    return {'epe': epe, 'd1': d1, 'd3': d3}


# ==============================================================================
# RESTAURATION PA-DIFF (appel externe simplifié)
# ==============================================================================
def restore_image_padiff(input_path, output_path):
    """Restaure UNE image via PA-Diff en l'isolant dans un dossier temporaire."""
    import subprocess, os, shutil, tempfile
    input_path  = Path(input_path)
    output_path = Path(output_path)

    # Créer un dossier temp contenant uniquement cette image
    with tempfile.TemporaryDirectory() as tmp_in:
        tmp_img = Path(tmp_in) / input_path.name
        shutil.copy2(str(input_path), str(tmp_img))

        tmp_out = output_path.parent
        tmp_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            'python3', str(PA_DIFF_ROOT / 'enhance_dataset.py'),
            '--input_dir',  str(tmp_in),
            '--output_dir', str(tmp_out),
            '--max_images', '1'
        ]
        env = os.environ.copy()
        env['PYTHONPATH'] = str(PA_DIFF_ROOT)
        result = subprocess.run(cmd, cwd=str(PA_DIFF_ROOT), env=env,
                                capture_output=True, text=True, timeout=900)
        if result.returncode != 0:
            print(f"  [ERREUR restore] code={result.returncode}")
            print(f"  STDERR: {result.stderr[-400:]}")

    return output_path.exists()


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=str, default='coral',
                        choices=['coral', 'default', 'industry', 'ship'])
    parser.add_argument('--max_images', type=int, default=5)
    parser.add_argument('--skip_restore', action='store_true',
                        help='Ne pas restaurer (utiliser les images déjà restaurées)')
    args = parser.parse_args()

    scene_dir = UWSCENE_ROOT / args.scene
    out_dir   = OUT_DIR_BASE / args.scene
    out_dir.mkdir(parents=True, exist_ok=True)
    rest_dir  = out_dir / 'restored_left'
    rest_dir.mkdir(exist_ok=True)

    # Lire le fichier de split test
    txt_file = UWSCENE_ROOT.parent / 'txts' / f'{args.scene}_test.txt'
    pairs = []
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                pairs.append(parts)

    pairs = pairs[:args.max_images]
    print(f"=== UWScene EPE Evaluation — Scène: {args.scene} ===")
    print(f"Images à évaluer : {len(pairs)}\n")

    model = load_igev_model()
    print(f"✅ IGEV chargé sur {DEVICE}\n")

    # Base pour les chemins relatifs du fichier txt : UWScene/
    UW_BASE = UWSCENE_ROOT

    results = []
    for i, (left_rel, right_rel, disp_rel) in enumerate(pairs):
        left_path  = UW_BASE / left_rel
        right_path = UW_BASE / right_rel
        disp_path  = UW_BASE / disp_rel
        stem = Path(left_path).stem

        print(f"[{i+1}/{len(pairs)}] {stem}")

        # Ground Truth
        gt_disp = read_pfm(str(disp_path))

        # --- Inférence sur image claire (upper bound) ---
        print(f"  → IGEV sur image claire (GT)...")
        disp_clean = infer_disparity(model, str(left_path), str(right_path))
        epe_clean  = compute_epe(disp_clean, gt_disp)

        # --- Simulation dégradation underwater ---
        # (Sans modèle de dégradation synthétique, on simule avec flou + teinte)
        img_orig = np.array(Image.open(str(left_path)).convert('RGB'))
        # Teinte bleu-verte + réduction de contraste (simule dégradation UW)
        img_deg  = img_orig.astype(float)
        img_deg[:, :, 0] *= 0.6   # Réduire canal rouge
        img_deg[:, :, 1] *= 0.85  # Réduire légèrement vert
        img_deg = np.clip(img_deg, 0, 255).astype(np.uint8)
        deg_path = out_dir / f'{stem}_degraded.png'
        Image.fromarray(img_deg).save(str(deg_path))

        print(f"  → IGEV sur image dégradée (simulée)...")
        disp_deg = infer_disparity(model, str(deg_path), str(right_path))
        epe_deg  = compute_epe(disp_deg, gt_disp)

        # --- Restauration PA-Diff ---
        rest_path = rest_dir / f'{stem}.png'
        disp_rest = None
        epe_rest  = {'epe': float('nan'), 'd1': float('nan'), 'd3': float('nan')}
        if not rest_path.exists() and not args.skip_restore:
            print(f"  → Restauration PA-Diff... (~5 min)")
            success = restore_image_padiff(str(left_path), str(rest_path))
            if not success:
                print(f"  ⚠️  Restauration échouée, EPE restaurée = N/A")
        elif not rest_path.exists():
            print(f"  ⚠️  Image restaurée introuvable — EPE restaurée = N/A")

        if rest_path.exists():
            print(f"  → IGEV sur image restaurée (PA-Diff)...")
            disp_rest = infer_disparity(model, str(rest_path), str(right_path))
            epe_rest  = compute_epe(disp_rest, gt_disp)

        # Sauvegarde figures
        ncols = 3 if disp_rest is not None else 2
        fig, axes = plt.subplots(2, ncols, figsize=(6*ncols, 10))
        fig.suptitle(f'UWScene EPE Evaluation — {args.scene} — {stem}', fontsize=13)

        vmin, vmax = 0, gt_disp[np.isfinite(gt_disp)].max()

        axes[0,0].imshow(img_orig); axes[0,0].set_title('Image Originale (Propre)'); axes[0,0].axis('off')
        axes[0,1].imshow(img_deg);  axes[0,1].set_title('Image Dégradée (Simulée)'); axes[0,1].axis('off')
        axes[1,0].imshow(gt_disp,  cmap='jet', vmin=vmin, vmax=vmax); axes[1,0].set_title(f'GT Disparité'); axes[1,0].axis('off')
        axes[1,1].imshow(disp_deg, cmap='jet', vmin=vmin, vmax=vmax); axes[1,1].set_title(f'IGEV (dégradé) EPE={epe_deg["epe"]:.2f}px'); axes[1,1].axis('off')

        if disp_rest is not None:
            rest_img = np.array(Image.open(str(rest_path)).convert('RGB'))
            axes[0,2].imshow(rest_img);   axes[0,2].set_title('Image Restaurée (PA-Diff)'); axes[0,2].axis('off')
            axes[1,2].imshow(disp_rest, cmap='jet', vmin=vmin, vmax=vmax); axes[1,2].set_title(f'IGEV (restauré) EPE={epe_rest["epe"]:.2f}px'); axes[1,2].axis('off')

        plt.tight_layout()
        plt.savefig(out_dir / f'{stem}_epe_comparison.png', dpi=120, bbox_inches='tight')
        plt.close()

        results.append({
            'image': stem,
            'epe_clean': epe_clean['epe'],  'd1_clean': epe_clean['d1'],
            'epe_deg':   epe_deg['epe'],    'd1_deg':   epe_deg['d1'],
            'epe_rest':  epe_rest['epe'],   'd1_rest':  epe_rest['d1'],
            'gain_epe':  epe_deg['epe'] - epe_rest['epe']  # positif = amélioration
        })
        print(f"  EPE — Clair: {epe_clean['epe']:.2f}  Dégradé: {epe_deg['epe']:.2f}  Restauré: {epe_rest['epe']:.2f}  Gain: {results[-1]['gain_epe']:+.2f}")

    # Résumé CSV
    if not results:
        print("\n⚠️  Aucun résultat — toutes les images restaurées étaient manquantes.")
        print("   Lance sans --skip_restore pour restaurer les images avec PA-Diff.")
        return

    csv_path = out_dir / 'epe_results.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Tableau récapitulatif
    arr = np.array([[r['epe_clean'], r['epe_deg'], r['epe_rest'], r['gain_epe']] for r in results])
    means = arr.mean(axis=0)
    print("\n" + "=" * 65)
    print(f"RÉSULTATS MOYENS — {args.scene} ({len(results)} images)")
    print("=" * 65)
    print(f"  IGEV sur image claire (upper bound) : EPE = {means[0]:.2f} px")
    print(f"  IGEV sur image dégradée (baseline)  : EPE = {means[1]:.2f} px")
    print(f"  IGEV sur image restaurée (PA-Diff)  : EPE = {means[2]:.2f} px")
    print(f"  Gain PA-Diff vs dégradée            : {means[3]:+.2f} px")
    print(f"\n✅ Résultats dans : {out_dir}")
    print(f"   CSV : {csv_path.name}")
    print(f"   Figures : *_epe_comparison.png")


if __name__ == '__main__':
    main()
