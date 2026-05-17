import torch
import torch.nn as nn

class RoundPass(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g

class Quantizer(nn.Module):
    def __init__(self, levels):
        super().__init__()
        self.levels = levels

    def forward(self, x, training):
        x = x * (self.levels - 1)
        if training:
            x = x + (torch.rand_like(x) - 0.5)
        else:
            x = torch.round(x)
        return x

    def dequant(self, x):
        return x / (self.levels - 1)


class Encoder(nn.Module):
    def __init__(self, latent_channels):
        super().__init__()
        # 128 -> 64 -> 32 -> 16 -> 8
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, latent_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, latent_channels):
        super().__init__()
        # 8 -> 16 -> 32 -> 64 -> 128
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(latent_channels, 128, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class AutoEncoder(nn.Module):
    def __init__(self, latent_channels, quant_levels):
        super().__init__()
        self.encoder = Encoder(latent_channels)
        self.decoder = Decoder(latent_channels)
        self.quant = Quantizer(quant_levels)

    def forward(self, x):
        z = self.encoder(x)
        z = self.quant(z, self.training)
        z = self.quant.dequant(z)
        out = self.decoder(z)
        return out
