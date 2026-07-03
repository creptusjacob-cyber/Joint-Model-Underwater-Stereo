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
      - left_raw/   : Degraded left images
      - right_raw/  : Degraded right images
      - left_gt/    : Clean ground truth left images
      - disp_gt/    : Ground truth disparity maps (.pfm or .npy)
    """
    def __init__(self, root_dir, image_size=(256, 256), is_train=True):
        self.root_dir = root_dir
        self.image_size = image_size
        self.is_train = is_train
        
        # Adjust these folder names based on the actual UWStereo extracted structure
        self.left_raw_dir = os.path.join(root_dir, 'left_raw')
        self.right_raw_dir = os.path.join(root_dir, 'right_raw')
        self.left_gt_dir = os.path.join(root_dir, 'left_gt')
        self.disp_gt_dir = os.path.join(root_dir, 'disp_gt')
        
        self.left_raw_files = sorted(glob.glob(os.path.join(self.left_raw_dir, '*.*')))
        
        # Standard transformations
        self.img_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.left_raw_files)

    def __getitem__(self, idx):
        filename = os.path.basename(self.left_raw_files[idx])
        base_name = os.path.splitext(filename)[0]
        
        # Image paths
        left_raw_path = self.left_raw_files[idx]
        right_raw_path = os.path.join(self.right_raw_dir, filename)
        left_gt_path = os.path.join(self.left_gt_dir, filename)
        
        # Assuming disparity is saved as .pfm or .npy, try both
        disp_gt_path = os.path.join(self.disp_gt_dir, f"{base_name}.pfm")
        if not os.path.exists(disp_gt_path):
            disp_gt_path = os.path.join(self.disp_gt_dir, f"{base_name}.npy")

        # Load images
        try:
            left_raw = Image.open(left_raw_path).convert('RGB')
            right_raw = Image.open(right_raw_path).convert('RGB')
            left_gt = Image.open(left_gt_path).convert('RGB')
            
            # Apply transforms [3, H, W]
            left_raw = self.img_transform(left_raw)
            right_raw = self.img_transform(right_raw)
            left_gt = self.img_transform(left_gt)
            
            # Load disparity
            if disp_gt_path.endswith('.pfm') and os.path.exists(disp_gt_path):
                disp, _ = read_pfm(disp_gt_path)
                # Resize disparity: this is tricky, best to interpolate via torch
                disp = torch.from_numpy(disp.copy()).unsqueeze(0) # [1, H, W]
            elif disp_gt_path.endswith('.npy') and os.path.exists(disp_gt_path):
                disp = np.load(disp_gt_path)
                disp = torch.from_numpy(disp).unsqueeze(0)
            else:
                # Fallback if no disparity is found (e.g. for pure inference)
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
