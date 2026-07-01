import sys
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(_SCRIPT_DIR, 'core'))

import re

import argparse
import glob
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from igev_stereo import IGEVStereo
from utils.utils import InputPadder
from PIL import Image
from matplotlib import pyplot as plt
import os
import skimage.io
import cv2

# Fix 1 : MPS pour Apple Silicon, sinon CPU
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


def save_disp(disp_np, save_path, vmin=None, vmax=None, cmap='turbo'):
   
    h, w = disp_np.shape
    dpi = 100
    fig_w, fig_h = w / dpi, h / dpi

    if vmin is None or vmax is None:
        valid = disp_np[disp_np > 0]
        if len(valid) > 0:
            vmin = np.percentile(valid, 2) if vmin is None else vmin
            vmax = np.percentile(valid, 98) if vmax is None else vmax
        else:
            vmin, vmax = 0, 1

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(disp_np, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

def save_pfm(filename, image, scale=1):
    file = open(filename, "wb")
    color = None

    image = np.flipud(image)
    # print(image.shape)

    if image.dtype.name != 'float32':
        raise Exception('Image dtype must be float32.')

    if len(image.shape) == 3 and image.shape[2] == 3:  # color image
        color = True
    elif len(image.shape) == 2 or len(image.shape) == 3 and image.shape[2] == 1:  # greyscale
        color = False
    else:
        raise Exception('Image must have H x W x 3, H x W x 1 or H x W dimensions.')

    file.write('PF\n'.encode('utf-8') if color else 'Pf\n'.encode('utf-8'))
    file.write('{} {}\n'.format(image.shape[1], image.shape[0]).encode('utf-8'))

    endian = image.dtype.byteorder

    if endian == '<' or endian == '=' and sys.byteorder == 'little':
        scale = -scale

    file.write(('%f\n' % scale).encode('utf-8'))

    image.tofile(file)
    file.close()


def demo(args):
    # Fix 2 : pas de DataParallel (CUDA uniquement), chargement sur le bon device
    model = IGEVStereo(args)
    state_dict = torch.load(args.restore_ckpt, map_location=DEVICE)
    # Fix 3 : nettoyer les clés "module." si le checkpoint vient d'un DataParallel
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.to(DEVICE)
    model.eval()

    output_directory = Path(args.output_directory)
    output_directory.mkdir(exist_ok=True)

    with torch.no_grad():
        left_images = sorted(glob.glob(args.left_imgs, recursive=True))
        right_images = sorted(glob.glob(args.right_imgs, recursive=True))
        print(f"Found {len(left_images)} images. Saving files to {output_directory}/")

        for (imfile1, imfile2) in tqdm(list(zip(left_images, right_images))):
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)
            # Fix 6 : si les deux caméras ont des résolutions différentes, redimensionner image2
            if image1.shape != image2.shape:
                image2 = torch.nn.functional.interpolate(
                    image2, size=(image1.shape[2], image1.shape[3]),
                    mode='bilinear', align_corners=False
                )
            padder = InputPadder(image1.shape, divis_by=32)
            image1, image2 = padder.pad(image1, image2)
            disp = model(image1, image2, iters=args.valid_iters, test_mode=True)
            disp = padder.unpad(disp)

            # Fix 4 : garder le nom original mais forcer l'extension .png
            base_name = os.path.splitext(imfile1.split('/')[-1])[0] + '.png'
            file_stem = os.path.join(output_directory, base_name)

            disp = disp.cpu().numpy().squeeze()

            # Fix 5 : carte colorée jet EN PLUS du PNG 16-bit
            colored_path = file_stem.replace('.png', '_color.png')
            #plt.imsave(colored_path, disp, cmap='jet')

            save_disp(disp, colored_path)
            pfm_path = file_stem.replace('.png', '.pfm')
            save_pfm(pfm_path, disp)

            #  if args.save_png:
            #   disp_16 = np.round(disp * 256).astype(np.uint16)
            #  skimage.io.imsave(file_stem, disp_16)

            # if args.save_numpy:
            #     np.save(file_stem.replace('.png', '.npy'), disp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore_ckpt', help="restore checkpoint",
                        default=os.path.join(_SCRIPT_DIR, 'pretrained_models/sceneflow/igev-stereo.pth'))
    parser.add_argument('--save_png', action='store_true', default=True,
                        help='save output as gray images')
    parser.add_argument('--save_numpy', action='store_true',
                        help='save output as numpy arrays')
    parser.add_argument('-l', '--left_imgs',
                        help="path to all first (left) frames",
                        default=os.path.join(_SCRIPT_DIR, "../uw-stereo-data/shanhu-images-v2/camera1/*.jpg"))
    parser.add_argument('-r', '--right_imgs',
                        help="path to all second (right) frames",
                        default=os.path.join(_SCRIPT_DIR, "../uw-stereo-data/shanhu-images-v2/camera2/*.jpg"))
    parser.add_argument('--output_directory',
                        help="directory to save output",
                        default=os.path.join(_SCRIPT_DIR, "uw-output-igev-stereo-shanhu"))
    parser.add_argument('--mixed_precision', action='store_true',
                        help='use mixed precision')
    parser.add_argument('--precision_dtype', default='float32',
                        choices=['float16', 'bfloat16', 'float32'])
    parser.add_argument('--valid_iters', type=int, default=16)
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3)
    parser.add_argument('--corr_levels', type=int, default=2)
    parser.add_argument('--corr_radius', type=int, default=4)
    parser.add_argument('--n_downsample', type=int, default=2)
    parser.add_argument('--n_gru_layers', type=int, default=3)
    parser.add_argument('--max_disp', type=int, default=192)

    args = parser.parse_args()
    demo(args)

    