import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NoiseEmbedding


class CondBatchNorm2d(nn.Module):
    """BatchNorm suivie d'une transformation affine dépendant de la condition.
    h_out = (1 + delta_gamma(cond)) * BN(h) + beta(cond)
    Les corrections sont initialisées à zéro, pour commencer près de BN(h).
    """

    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(nb_channels, affine=False)
        self.affine = nn.Linear(cond_channels, 2 * nb_channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        delta_gamma, beta = self.affine(cond).chunk(2, dim=1)
        delta_gamma = delta_gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return (1 + delta_gamma) * self.norm(x) + beta


class CondResidualBlock(nn.Module):
    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()
        self.norm1 = CondBatchNorm2d(nb_channels, cond_channels)
        self.conv1 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, padding=1)
        self.norm2 = CondBatchNorm2d(nb_channels, cond_channels)
        self.conv2 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.norm1(x, cond)))
        y = self.conv2(F.relu(self.norm2(y, cond)))
        return x + y


class CondModel(nn.Module):
    """Même interface que model.Model ; c_noise est utilisé à chaque bloc."""

    def __init__(
        self,
        image_channels: int,
        nb_channels: int,
        num_blocks: int,
        cond_channels: int,
    ) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(cond_channels)
        self.conv_in = nn.Conv2d(image_channels, nb_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([
            CondResidualBlock(nb_channels, cond_channels)
            for _ in range(num_blocks)
        ])
        self.conv_out = nn.Conv2d(nb_channels, image_channels, kernel_size=3, padding=1)

    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise)  # [B, cond_channels]
        x = self.conv_in(noisy_input)
        for block in self.blocks:
            x = block(x, cond)
        return self.conv_out(x)