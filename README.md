# LapGSR: Laplacian Pyramid Guided Thermal Image Super-Resolution

LapGSR is a deep learning model designed for thermal image super-resolution using a Laplacian pyramid architecture guided by high-resolution RGB images. This project implements a novel approach to enhance the resolution of low-resolution thermal images by leveraging complementary information from high-resolution RGB images.

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Dataset Structure](#dataset-structure)
- [Configuration](#configuration)
- [Training](#training)
- [Inference](#inference)
- [Loss Functions](#loss-functions)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Citation](#citation)

## Overview

Thermal imaging is crucial for various applications including surveillance, medical diagnostics, and remote sensing. However, thermal sensors often produce lower resolution images compared to their visible light counterparts. LapGSR addresses this challenge by using high-resolution RGB images to guide the super-resolution of low-resolution thermal images through a Laplacian pyramid decomposition approach.

The model leverages the structural correlation between RGB and thermal images to reconstruct fine-grained thermal details that are consistent with the high-resolution RGB guidance.

## Architecture

The LapGSR model follows a multi-scale approach using a Laplacian pyramid decomposition:

1. **Laplacian Pyramid Decomposition**: The high-resolution RGB image is decomposed into multiple scales using a Laplacian pyramid
2. **Multi-Scale Feature Extraction**: Three branches (Low, Mid, High) process different scales of the pyramid
3. **Feature Fusion**: Features from different scales are progressively fused
4. **Upsampling**: Final upsampling to achieve the target resolution

## Features

- **Laplacian Pyramid Guidance**: Uses RGB image structure to guide thermal super-resolution
- **Multi-Scale Processing**: Processes information at different resolutions
- **Physics-Guided Loss**: Incorporates physical constraints for realistic results
- **Energy Conservation**: Ensures energy preservation across scales
- **Perceptual Loss**: Uses VGG-based perceptual similarity
- **Configurable Architecture**: Easy to modify hyperparameters

## Installation

### Prerequisites
- Python 3.7+
- PyTorch 1.8+
- CUDA-compatible GPU (recommended)

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/LapGSR.git
cd LapGSR

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
The project requires the following packages:
- torch
- torchvision
- pillow
- numpy
- pyyaml

## Dataset Structure

The dataset should be organized as follows:

```
data/
├── train/
│   ├── rgb/          # High-resolution RGB images
│   ├── thermal_lr/   # Low-resolution thermal images
│   └── thermal_hr/   # High-resolution thermal images (ground truth)
├── val/
│   ├── rgb/
│   ├── thermal_lr/
│   └── thermal_hr/
└── test/
    ├── rgb/
    └── thermal_lr/
```

Image pairs should have the same filename across different modalities (e.g., `image001.png` in all folders).

## Configuration

The `config.yaml` file contains all configurable parameters:

```yaml
# Dataset paths
data:
  train_rgb_dir: "data/train/rgb/"
  train_thermal_lr_dir: "data/train/thermal_lr/"
  train_thermal_hr_dir: "data/train/thermal_hr/"
  val_rgb_dir: "data/val/rgb/"
  val_thermal_lr_dir: "data/val/thermal_lr/"
  val_thermal_hr_dir: "data/val/thermal_hr/"
  test_rgb_dir: "data/test/rgb/"
  test_thermal_lr_dir: "data/test/thermal_lr/"

# Training parameters
training:
  batch_size: 8
  num_epochs: 100
  learning_rate: 0.0001
  device: "cuda"  # or "cpu"

# Loss weights
loss_weights:
  pixel_loss: 1.0
  perceptual_loss: 0.01
  physics_guided_loss: 0.1
  energy_conservation_loss: 0.1

# Checkpoints, outputs, and logs
paths:
  checkpoints_dir: "checkpoints/"
  outputs_dir: "outputs/sr_thermal/"
  logs_dir: "outputs/logs/"

# Model parameters
model:
  scale_factor: 4
  num_features: 32
  num_residual_blocks: 2
```

## Training

To train the model:

```bash
python train.py
```

The training script will:
- Load the dataset using the configured paths
- Initialize the LapGSR model
- Train using the combined loss function
- Save checkpoints after each epoch
- Print training progress

### Training Details
- Uses Adam optimizer with the specified learning rate
- Combines four different loss functions with configurable weights
- Saves model checkpoints after each epoch
- Outputs training loss for monitoring

## Inference

To run inference on test data:

```bash
python test.py
```

The inference script will:
- Load the trained model from checkpoints
- Process test data (low-resolution thermal + high-resolution RGB)
- Generate super-resolved thermal images
- Save outputs to the specified directory

### Custom Inference
For custom inference, you can load the model in your own script:

```python
import torch
from model import LapGSR

model = LapGSR()
model.load_state_dict(torch.load('checkpoints/lapgsr_best.pth'))
model.eval()

# Example usage
with torch.no_grad():
    sr_thermal = model(thermal_lr, rgb_hr)
```

## Loss Functions

The model uses a combination of four loss functions:

### 1. Pixel Loss (L1)
Standard L1 distance between predicted and ground truth images for pixel-level accuracy.

### 2. Perceptual Loss
Uses a pretrained VGG-19 network to compute feature-level similarity, ensuring perceptually meaningful results.

### 3. Physics-Guided Loss
Ensures gradient consistency between low-resolution input and super-resolved output, preserving structural information.

### 4. Energy Conservation Loss
Maintains energy balance across different scales, ensuring physical plausibility.

The total loss is computed as:
```
Total Loss = λ₁ × Pixel Loss + λ₂ × Perceptual Loss + λ₃ × Physics-Guided Loss + λ₄ × Energy Conservation Loss
```

## Model Architecture

The LapGSR model consists of:

### Laplacian Pyramid Decomposition
```python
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
```

### Residual Blocks
Basic building blocks with skip connections for improved gradient flow.

### Branch Architecture
- **LTB (Low Thermal Branch)**: Processes low-frequency information
- **MTB (Mid Thermal Branch)**: Processes mid-frequency information  
- **HTB (High Thermal Branch)**: Processes high-frequency information

Each branch consists of:
- Head convolution with Instance Normalization and Leaky ReLU
- Multiple residual blocks
- Tail convolution

## Results

The model produces high-resolution thermal images with:
- Improved spatial resolution (4x upsampling by default)
- Preserved thermal characteristics
- Enhanced structural details guided by RGB information
- Consistent energy distribution

## Citation

If you use this code in your research, please cite:

```
@misc{lapgsr2023,
  author = Tanmay Shahare,
  title = {LapGSR: Laplacian Pyramid Guided Thermal Image Super-Resolution},
  year = {2023},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/yourusername/LapGSR}}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- This project builds upon advances in multi-modal image super-resolution
- Thanks to the PyTorch community for providing excellent deep learning tools
