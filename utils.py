import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np

class PairedThermalDataset(Dataset):
    def __init__(self, rgb_dir, thermal_lr_dir, thermal_hr_dir=None, transform=None):
        self.rgb_files = sorted(os.listdir(rgb_dir))
        self.thermal_lr_files = sorted(os.listdir(thermal_lr_dir))
        self.thermal_hr_dir = thermal_hr_dir
        self.transform = transform
        self.rgb_dir = rgb_dir
        self.thermal_lr_dir = thermal_lr_dir
        self.thermal_hr_files = sorted(os.listdir(thermal_hr_dir)) if thermal_hr_dir else None

    def __len__(self):
        return len(self.rgb_files)

    def __getitem__(self, idx):
        rgb = Image.open(os.path.join(self.rgb_dir, self.rgb_files[idx])).convert('RGB')
        thermal_lr = Image.open(os.path.join(self.thermal_lr_dir, self.thermal_lr_files[idx])).convert('L')
        if self.transform:
            rgb = self.transform(rgb)
            thermal_lr = self.transform(thermal_lr)
        else:
            rgb = torch.tensor(np.array(rgb)).permute(2,0,1).float() / 255.
            thermal_lr = torch.tensor(np.array(thermal_lr)).unsqueeze(0).float() / 255.
        sample = {'rgb': rgb, 'thermal_lr': thermal_lr}
        if self.thermal_hr_dir:
            thermal_hr = Image.open(os.path.join(self.thermal_hr_dir, self.thermal_hr_files[idx])).convert('L')
            thermal_hr = torch.tensor(np.array(thermal_hr)).unsqueeze(0).float() / 255.
            sample['thermal_hr'] = thermal_hr
        return sample

def psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse)).item()
