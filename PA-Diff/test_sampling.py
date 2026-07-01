import torch
import data as Data
import model as Model
import core.logger as Logger
import core.metrics as Metrics
import numpy as np
from PIL import Image
import os
import argparse

# Config args mock
class Args:
    config = 'config/underwater.json'
    phase = 'val'
    gpu_ids = None
    debug = False
    enable_wandb = False
    log_infer = False

if __name__ == '__main__':
    args = Args()
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)

    # Load only 1 image
    opt['datasets']['val']['data_len'] = 1
    opt['datasets']['val']['num_workers'] = 0
    val_set = Data.create_dataset(opt['datasets']['val'], 'val')
    val_loader = Data.create_dataloader(val_set, opt['datasets']['val'], 'val')
    val_data = next(iter(val_loader))

    # Model
    model_obj = Model.create_model(opt)
    model_obj.load_network()
    model_obj.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')

    model_obj.feed_data(val_data)
    hr = Metrics.tensor2img(model_obj.data['HR'])

    def evaluate_cand(name, cand=None, sample_proc='ddim'):
        model_obj.netG.sample_proc = sample_proc
        with torch.no_grad():
            model_obj.test(continous=False, cand=cand)
        sr = Metrics.tensor2img(model_obj.get_current_visuals(need_LR=False)['SR'])
        psnr = Metrics.calculate_psnr(sr, hr)
        print(f"[{name}] PSNR: {psnr:.2f} dB")
        
    print("--- EVALUATION DU MODELE (DDIM 100 steps) ---")
    cand_100 = np.linspace(1999, 0, 100, dtype=int)
    
    model_obj.netG.sample_proc = 'ddim'
    with torch.no_grad():
        model_obj.test(continous=False, cand=cand_100)
        
    sr = Metrics.tensor2img(model_obj.get_current_visuals(need_LR=False)['SR'])
    inf = Metrics.tensor2img(model_obj.get_current_visuals(need_LR=False)['INF'])
    
    psnr = Metrics.calculate_psnr(sr, hr)
    ssim = Metrics.calculate_ssim(sr, hr)
    
    print(f"PSNR : {psnr:.2f} dB")
    print(f"SSIM : {ssim:.4f}")
    
    Image.fromarray(inf).save('00_input_degraded.png')
    Image.fromarray(sr).save('01_output_restored.png')
    Image.fromarray(hr).save('02_reference_groundtruth.png')
    
    print("Les images ont été sauvegardées dans le dossier courant :")
    print("- 00_input_degraded.png")
    print("- 01_output_restored.png")
    print("- 02_reference_groundtruth.png")

