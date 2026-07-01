import os
import glob
import time
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import torch
import torchvision.transforms.functional as TF

import core.logger as Logger
import model as Model
import core.metrics as Metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/underwater.json')
    parser.add_argument('--input_dir', type=str, required=True, help='Dossier contenant les images à restaurer')
    parser.add_argument('--output_dir', type=str, required=True, help='Dossier où sauvegarder les images restaurées')
    parser.add_argument('--max_images', type=int, default=-1, help='Nombre max d images à traiter')
    parser.add_argument('--steps', type=int, default=50, help='Nombre de steps DDIM (50=rapide, 100=qualité max)')
    parser.add_argument('--skip_existing', action='store_true', default=True, help='Ignorer les images déjà traitées')
    args = parser.parse_args()

    # Init config
    args.phase = 'val'
    args.gpu_ids = None
    args.enable_wandb = False
    args.debug = False

    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Device:', device)

    # Load model
    model_obj = Model.create_model(opt)
    model_obj.load_network()
    model_obj.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')
    
    # Configure DDIM (steps configurable, défaut 50 pour vitesse optimale)
    model_obj.netG.sample_proc = 'ddim'
    cand = np.linspace(1999, 0, args.steps, dtype=int)
    print(f'DDIM steps: {args.steps}')

    # Prepare directories
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find images
    image_paths = sorted(glob.glob(str(input_dir / '*.png')) + glob.glob(str(input_dir / '*.jpg')))
    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]
    print(f"Trouvé {len(image_paths)} images à traiter dans {input_dir}")

    for idx, path in enumerate(image_paths):
        out_name = Path(path).name
        out_path = output_dir / out_name

        # Skip si déjà traité
        if args.skip_existing and out_path.exists():
            print(f"[{idx+1}/{len(image_paths)}] Ignorée (déjà traitée) : {out_name}")
            continue

        t0 = time.time()
        
        # Load and pad image to be multiple of 16 (required for UNet)
        img = Image.open(path).convert('RGB')
        w, h = img.size
        
        pad_w = (16 - w % 16) % 16
        pad_h = (16 - h % 16) % 16
        if pad_w != 0 or pad_h != 0:
            img = TF.pad(img, (0, 0, pad_w, pad_h), padding_mode='reflect')
            
        # Convert to tensor [-1, 1]
        img_tensor = TF.to_tensor(img).unsqueeze(0).to(device)
        img_tensor = img_tensor * 2.0 - 1.0

        # Feed model
        val_data = {'SR': img_tensor, 'HR': img_tensor, 'Index': torch.tensor(idx)}
        
        with torch.no_grad():
            model_obj.feed_data(val_data)
            model_obj.test(continous=False, cand=cand)
            visuals = model_obj.get_current_visuals(need_LR=False)
            sr_last = visuals['SR']

        sr_img = Metrics.tensor2img(sr_last)
        
        # Crop back to original size
        if pad_w != 0 or pad_h != 0:
            sr_img = sr_img[:h, :w, :]

        # Save
        Image.fromarray(sr_img).save(out_path)
        
        t1 = time.time()
        print(f"[{idx+1}/{len(image_paths)}] Restaurée : {out_name} (Temps: {t1-t0:.2f}s)")

if __name__ == '__main__':
    main()
