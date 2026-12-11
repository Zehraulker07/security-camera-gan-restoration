import torch
import torch.nn as nn

# Colab'daki Generator ve ResidualBlock sınıflarını eğitim bitince buraya yapıştır.
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        return self.net(x)