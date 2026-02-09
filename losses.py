import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class PixelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
    def forward(self, pred, target):
        return self.l1(pred, target)

class PerceptualLoss(nn.Module):
    def __init__(self, layers=['3', '8', '17', '26'], device='cuda'):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features.to(device).eval()
        self.layers = layers
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg_slices = nn.ModuleList()
        prev_idx = 0
        for l in layers:
            l = int(l)
            self.vgg_slices.append(nn.Sequential(*list(vgg.children())[prev_idx:l+1]))
            prev_idx = l + 1
        self.device = device

    def forward(self, input, target):
        loss = 0
        x = input.repeat(1, 3, 1, 1) if input.shape[1] == 1 else input
        y = target.repeat(1, 3, 1, 1) if target.shape[1] == 1 else target
        for vgg_slice in self.vgg_slices:
            x = vgg_slice(x)
            y = vgg_slice(y)
            loss += F.l1_loss(x, y)
        return loss

def physics_guided_loss(sr_thermal, thermal_lr, scale_factor=4):
    grad_sr = torch.mean(torch.abs(sr_thermal[:, :, :, :-1] - sr_thermal[:, :, :, 1:])) + \
              torch.mean(torch.abs(sr_thermal[:, :, :-1, :] - sr_thermal[:, :, 1:, :]))
    grad_lr = torch.mean(torch.abs(thermal_lr[:, :, :, :-1] - thermal_lr[:, :, :, 1:])) + \
              torch.mean(torch.abs(thermal_lr[:, :, :-1, :] - thermal_lr[:, :, 1:, :]))
    return F.l1_loss(grad_sr, grad_lr)

def energy_conservation_loss(sr_thermal, thermal_lr, scale_factor=4):
    sr_energy = torch.sum(sr_thermal, dim=[1,2,3])
    lr_energy = torch.sum(thermal_lr, dim=[1,2,3]) * (scale_factor**2)
    return F.l1_loss(sr_energy, lr_energy)
