import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from model import LapGSR
from utils import PairedThermalDataset
from losses import PixelLoss, PerceptualLoss, physics_guided_loss, energy_conservation_loss
import os

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

device = torch.device(config['training']['device'])
batch_size = config['training']['batch_size']
lr = config['training']['learning_rate']
epochs = config['training']['num_epochs']

dataset = PairedThermalDataset(
    config['data']['train_rgb_dir'], 
    config['data']['train_thermal_lr_dir'], 
    config['data']['train_thermal_hr_dir']
)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

model = LapGSR().to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)

pixel_loss_fn = PixelLoss()
perceptual_loss_fn = PerceptualLoss(device=device)

lambda_pixel = config['loss_weights']['pixel_loss']
lambda_perceptual = config['loss_weights']['perceptual_loss']
lambda_physics = config['loss_weights']['physics_guided_loss']
lambda_energy = config['loss_weights']['energy_conservation_loss']

os.makedirs(config['paths']['checkpoints_dir'], exist_ok=True)

for epoch in range(epochs):
    model.train()
    tot_loss = 0
    for batch in loader:
        rgb = batch['rgb'].to(device)
        thermal_lr = batch['thermal_lr'].to(device)
        thermal_hr = batch['thermal_hr'].to(device)

        output = model(thermal_lr, rgb)

        loss_pixel = pixel_loss_fn(output, thermal_hr)
        loss_percep = perceptual_loss_fn(output, thermal_hr)
        loss_physics = physics_guided_loss(output, thermal_lr)
        loss_energy = energy_conservation_loss(output, thermal_lr)

        loss = (lambda_pixel * loss_pixel) + (lambda_perceptual * loss_percep) + \
               (lambda_physics * loss_physics) + (lambda_energy * loss_energy)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {tot_loss/len(loader):.4f}")
    torch.save(model.state_dict(), os.path.join(config['paths']['checkpoints_dir'], f"lapgsr_epoch_{epoch+1}.pth"))
