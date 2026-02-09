import torch
import torch.nn as nn
import torch.nn.functional as F

def laplacian_pyramid(img, levels=3):
    pyrs = []
    current = img
    for _ in range(levels-1):
        next_ = F.avg_pool2d(current, 2)
        up = F.interpolate(next_, scale_factor=2, mode='bilinear', align_corners=False)
        lap = current - up
        pyrs.append(lap)
        current = next_
    pyrs.append(current)
    return pyrs[::-1]  # [L3, L2, L1]

class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, 1, 1)
        self.relu = nn.LeakyReLU(0.2)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1)
    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x))) + x

class LapGSRBranch(nn.Module):
    def __init__(self, in_c, out_c, num_blocks):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1),
            nn.InstanceNorm2d(out_c),
            nn.LeakyReLU(0.2)
        )
        self.body = nn.Sequential(*[ResidualBlock(out_c) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(out_c, out_c, 3, 1, 1)
    def forward(self, x):
        x = self.head(x)
        x = self.body(x)
        return self.tail(x)

class LapGSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.LTB = LapGSRBranch(1, 32, 2)
        self.MTB = LapGSRBranch(32, 32, 2)
        self.HTB = LapGSRBranch(32, 32, 2)
        self.final = nn.Conv2d(32, 1, 3, 1, 1)
    def forward(self, thermal_lr, rgb_hr):
        pyr_rgb = laplacian_pyramid(rgb_hr, 3)
        l1, l2, l3 = pyr_rgb
        
        # Process thermal LR through LTB
        ltb = self.LTB(thermal_lr)
        
        # Resize l1 to match ltb dimensions and multiply
        l1_resized = F.interpolate(l1.mean(dim=1, keepdim=True), size=ltb.shape[2:], mode='bilinear', align_corners=False)
        ltb = ltb * l1_resized
        
        # Resize l2 to match ltb dimensions and add
        l2_resized = F.interpolate(l2.mean(dim=1, keepdim=True), size=ltb.shape[2:], mode='bilinear', align_corners=False)
        mtb = self.MTB(ltb + l2_resized)
        
        # Resize l3 to match mtb dimensions and add
        l3_resized = F.interpolate(l3.mean(dim=1, keepdim=True), size=mtb.shape[2:], mode='bilinear', align_corners=False)
        htb = self.HTB(mtb + l3_resized)
        
        output = self.final(htb)
        return F.interpolate(output, scale_factor=4, mode='bilinear', align_corners=False)
