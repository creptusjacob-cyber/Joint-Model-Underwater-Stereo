import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np

# We'll use a standard image loader
# PFM loader for disparity ground truth
def read_pfm(file_path):
    import re
    with open(file_path, 'rb') as file:
        header = file.readline().rstrip()
        if header.decode("ascii") == 'PF':
            color = True
        elif header.decode("ascii") == 'Pf':
            color = False
        else:
            raise Exception('Not a PFM file.')
        
        dim_match = re.match(r'^(\d+)\s(\d+)\s$', file.readline().decode("ascii"))
        if dim_match:
            width, height = map(int, dim_match.groups())
        else:
            raise Exception('Malformed PFM header.')
            
        scale = float(file.readline().rstrip().decode("ascii"))
        if scale < 0: # little-endian
            endian = '<'
        else:
            endian = '>' # big-endian
            
        data = np.fromfile(file, endian + 'f')
        shape = (height, width, 3) if color else (height, width)
        data = np.reshape(data, shape)
        data = np.flipud(data)
        return data, scale

class UWStereoDataset(Dataset):
    """
    Standard PyTorch Dataset for UWStereo.
    Expects directories:
      UWScene/
        ├── coral/
        │   ├── images/
        │   │   ├── left/
        │   │   └── right/
        │   └── disparity/
        ├── ship/
        ...
    """
    def __init__(self, root_dir, image_size=(256, 256), is_train=True):
        self.root_dir = root_dir
        self.image_size = image_size
        self.is_train = is_train
        
        # L'utilisateur a passé /data/creptusjacob/UWStereo_Dataset en argument
        # On cherche donc le sous-dossier UWScene
        uwscene_dir = os.path.join(root_dir, 'UWScene')
        if not os.path.exists(uwscene_dir):
            uwscene_dir = root_dir # fallback si on passe directement le dossier
            
        # On collecte toutes les images de gauche dans toutes les scènes
        search_pattern = os.path.join(uwscene_dir, '*', 'images', 'left', '*.*')
        self.left_files = sorted(glob.glob(search_pattern))
        
        # Standard transformations
        self.img_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.left_files)

    def __getitem__(self, idx):
        left_path = self.left_files[idx]
        filename = os.path.basename(left_path)
        base_name = os.path.splitext(filename)[0]
        
        # Le dossier de la scène est 3 niveaux plus haut (ex: coral)
        scene_dir = os.path.dirname(os.path.dirname(os.path.dirname(left_path)))
        
        # Construire les chemins correspondants
        right_path = os.path.join(scene_dir, 'images', 'right', filename)
        
        # Le disparity peut être en pfm, npy ou png
        disp_path_pfm = os.path.join(scene_dir, 'disparity', f"{base_name}.pfm")
        disp_path_npy = os.path.join(scene_dir, 'disparity', f"{base_name}.npy")
        disp_path_png = os.path.join(scene_dir, 'disparity', f"{base_name}.png")
        
        disp_path = disp_path_pfm
        if not os.path.exists(disp_path):
            disp_path = disp_path_npy
        if not os.path.exists(disp_path):
            disp_path = disp_path_png

        # Load images
        try:
            left_raw = Image.open(left_path).convert('RGB')
            right_raw = Image.open(right_path).convert('RGB')
            
            # UWScene ne contient pas d'images "propres" (clean GT).
            # On crée un "Pseudo-Ground Truth" à la volée avec PIL pour éviter la Fonction Identité.
            from PIL import ImageOps, ImageEnhance
            left_gt = ImageOps.autocontrast(left_raw, cutoff=1)
            left_gt = ImageEnhance.Color(left_gt).enhance(1.5)
            
            # Apply transforms [3, H, W]
            left_raw = self.img_transform(left_raw)
            right_raw = self.img_transform(right_raw)
            left_gt = self.img_transform(left_gt)
            
            # Load disparity
            if disp_path.endswith('.pfm') and os.path.exists(disp_path):
                disp, _ = read_pfm(disp_path)
                disp = torch.from_numpy(disp.copy()).unsqueeze(0) # [1, H, W]
            elif disp_path.endswith('.npy') and os.path.exists(disp_path):
                disp = np.load(disp_path)
                disp = torch.from_numpy(disp).unsqueeze(0)
            elif disp_path.endswith('.png') and os.path.exists(disp_path):
                disp_img = Image.open(disp_path)
                disp = np.array(disp_img, dtype=np.float32) / 256.0 # standard scaling
                disp = torch.from_numpy(disp).unsqueeze(0)
            else:
                disp = torch.zeros((1, *left_raw.shape[1:]))

            # Resize disparity map to match image_size
            if disp.shape[1:] != self.image_size:
                disp = torch.nn.functional.interpolate(disp.unsqueeze(0), size=self.image_size, mode='nearest').squeeze(0)
                
            return {
                'left_raw': left_raw,
                'right_raw': right_raw,
                'left_gt': left_gt,
                'disp_gt': disp
            }
        except Exception as e:
            # Fallback if file missing
            print(f"Error loading index {idx}: {e}")
            c, h, w = 3, self.image_size[0], self.image_size[1]
            return {
                'left_raw': torch.zeros(c, h, w),
                'right_raw': torch.zeros(c, h, w),
                'left_gt': torch.zeros(c, h, w),
                'disp_gt': torch.zeros(1, h, w)
            }
