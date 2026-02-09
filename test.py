import yaml
import torch
from torch.utils.data import DataLoader
from model import LapGSR
from utils import PairedThermalDataset
import os
from PIL import Image

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

device = torch.device(config['training']['device'])

dataset = PairedThermalDataset(
    config['data']['test_rgb_dir'],
    config['data']['test_thermal_lr_dir'],
    None
)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

model = LapGSR().to(device)
checkpoint_path = os.path.join(config['paths']['checkpoints_dir'], "lapgsr_best.pth")
model.load_state_dict(torch.load(checkpoint_path))
model.eval()

os.makedirs(config['paths']['outputs_dir'], exist_ok=True)

with torch.no_grad():
    for i, batch in enumerate(loader):
        rgb = batch['rgb'].to(device)
        thermal_lr = batch['thermal_lr'].to(device)
        sr_thermal = model(thermal_lr, rgb)
        sr_np = (sr_thermal.squeeze().cpu().numpy() * 255).astype('uint8')
        Image.fromarray(sr_np).save(os.path.join(config['paths']['outputs_dir'], f'sr_{i:04d}.png'))
        print(f"Saved: sr_{i:04d}.png")
