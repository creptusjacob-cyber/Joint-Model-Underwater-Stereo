#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch

import core.logger as Logger
import data as Data
import model as Model
import core.metrics as Metrics

try:
    import lpips
except Exception:
    lpips = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c','--config',type=str,required=True)
    parser.add_argument('--checkpoint',type=str,default=None,
                        help='resume_state prefix (without _gen.pth)')
    parser.add_argument('--save_dir',type=str,default='results/validation_UIEB_90')
    parser.add_argument('--num_workers',type=int,default=0)
    args = parser.parse_args()

    # Ensure Logger.parse receives expected attributes
    if not hasattr(args, 'phase'):
        args.phase = 'val'
    if not hasattr(args, 'gpu_ids'):
        args.gpu_ids = None
    if not hasattr(args, 'enable_wandb'):
        args.enable_wandb = False
    if not hasattr(args, 'debug'):
        args.debug = False

    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)

    # force full validation set
    opt['datasets']['val']['data_len'] = -1
    opt['datasets']['val']['num_workers'] = args.num_workers
    if args.checkpoint:
        opt['path']['resume_state'] = args.checkpoint

    # create dataset and dataloader
    val_set = Data.create_dataset(opt['datasets']['val'], 'val')
    val_loader = Data.create_dataloader(val_set, opt['datasets']['val'], 'val')

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Device:', device)

    # create model and load checkpoint
    model_obj = Model.create_model(opt)
    model_obj.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')

    lpips_fn = None
    try:
        import lpips as _lp
        lpips_fn = _lp.LPIPS(net='alex').to(device)
    except Exception:
        print('LPIPS not installed; perceptual metric will be skipped. Install via `pip install lpips`')

    out_root = Path(args.save_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    metrics = []
    start_all = time.time()
    cand_100 = np.linspace(1999, 0, 100, dtype=int)
    model_obj.netG.sample_proc = 'ddim'

    for i, val_data in enumerate(val_loader):
        with torch.no_grad():
            model_obj.feed_data(val_data)
            t0 = time.time()
            model_obj.test(continous=False, cand=cand_100)
            t1 = time.time()
            visuals = model_obj.get_current_visuals(need_LR=False)

            sr_last = visuals['SR']    # shape [C, H, W] — final output
            hr = visuals['HR']
            inf = visuals['INF']

            sr_img  = Metrics.tensor2img(sr_last)  # (H, W, 3) uint8
            hr_img  = Metrics.tensor2img(hr)
            inf_img = Metrics.tensor2img(inf)

            Image.fromarray(sr_img).save(out_root/f'{i:03d}_sr.png')
            Image.fromarray(hr_img).save(out_root/f'{i:03d}_hr.png')
            Image.fromarray(inf_img).save(out_root/f'{i:03d}_inf.png')

            # Sanity check — dimensions must now always match since sr_last is [C, H, W]
            assert sr_img.shape == hr_img.shape, (
                f'Shape mismatch at idx {i}: sr={sr_img.shape}, hr={hr_img.shape}'
            )

            psnr_val = Metrics.calculate_psnr(sr_img, hr_img)
            ssim_val = Metrics.calculate_ssim(sr_img, hr_img)
            lpips_val = None
            if lpips_fn is not None:
                # Build LPIPS inputs from saved uint8 images to avoid shape mismatches
                sr_lp = torch.from_numpy((sr_img.astype('float32')/127.5 - 1.0)).permute(2,0,1).unsqueeze(0).to(device)
                hr_lp = torch.from_numpy((hr_img.astype('float32')/127.5 - 1.0)).permute(2,0,1).unsqueeze(0).to(device)
                lpips_val = float(lpips_fn(sr_lp, hr_lp).item())

            # Also compute baseline PSNR of raw input vs reference
            psnr_input = Metrics.calculate_psnr(inf_img, hr_img)
            metrics.append([i, float(psnr_val), float(ssim_val),
                            lpips_val if lpips_val is not None else -1.0,
                            float(psnr_input)])

            if (i+1) % 10 == 0:
                print(f'Processed {i+1} images (last took {t1-t0:.2f}s)')

    metrics.sort(key=lambda x: x[0])
    with open(out_root/'metrics_summary.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['idx','psnr_model','ssim_model','lpips_model','psnr_input_baseline'])
        writer.writerows(metrics)

    arr = np.array(metrics, dtype=float)
    mean = np.mean(arr[:,1:], axis=0)
    print(f'=== Results on {len(metrics)} images ===')
    print(f'  Model   — PSNR: {mean[0]:.4f} dB | SSIM: {mean[1]:.4f} | LPIPS: {mean[2]:.4f}')
    print(f'  Baseline (raw input) — PSNR: {mean[3]:.4f} dB')
    print(f'  Gain vs baseline: {mean[0]-mean[3]:+.4f} dB')
    print('Saved outputs to', out_root)
    print('Total time (s):', time.time()-start_all)

if __name__ == '__main__':
    main()
