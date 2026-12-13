# CNN résiduel et U-Net avec conditionnement additif ou affine sur le bruit.

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NoiseEmbedding, ResidualBlock

# Conditionnement affine : le bruit règle une échelle gamma et un décalage beta.
class CondBatchNorm2d(nn.Module):

    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()

        # affine=False : les coefficients sont prédits depuis le bruit, pas appris directement.
        self.norm = nn.BatchNorm2d(nb_channels, affine=False)

        # L’embedding [B,D] fournit deux coefficients par canal.
        self.affine = nn.Linear(cond_channels, 2 * nb_channels)

        # delta_gamma = beta = 0 : commencer avec une normalisation sans modulation.
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:

        delta_gamma, beta = self.affine(cond).chunk(2, dim=1)

        # [B,C,1,1] : les coefficients sont partagés sur les dimensions spatiales H et W.
        delta_gamma = delta_gamma[:, :, None, None]
        beta = beta[:, :, None, None]

        x_norm = self.norm(x)
        gamma = 1 + delta_gamma

        return gamma*x_norm + beta

# Conditionnement additif : le bruit ajoute seulement un décalage à la BatchNorm.
class AdditiveBatchNorm2d(nn.Module):

    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()

        self.norm = nn.BatchNorm2d(nb_channels)
        self.proj = nn.Linear(cond_channels, nb_channels)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor
    ) -> torch.Tensor:

        bias = self.proj(cond)
        bias = bias[:, :, None, None]

        return self.norm(x) + bias

# Le bloc apprend une correction de son entrée, modulée par le bruit.
class CondResidualBlock(nn.Module):
    def __init__(self, nb_channels: int, cond_channels: int, conditioning: str = "affine") -> None:
        super().__init__()
        if conditioning == "affine":
            norm_class = CondBatchNorm2d

        elif conditioning == "additive":
            norm_class = AdditiveBatchNorm2d

        else:
            raise ValueError(f"Conditionnement inconnu : {conditioning}")
        self.norm1 = norm_class(nb_channels, cond_channels)
        self.conv1 = nn.Conv2d(nb_channels, nb_channels,
                               kernel_size=3, padding=1)
        self.norm2 = norm_class(nb_channels, cond_channels)
        self.conv2 = nn.Conv2d(nb_channels, nb_channels,
                               kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.norm1(x, cond)))
        y = self.conv2(F.relu(self.norm2(y, cond)))
        # La connexion résiduelle conserve x et lui ajoute la correction apprise.
        return x + y

# Même interface que les blocs conditionnés, mais la condition est ignorée.
# Cela permet de construire aussi le U-Net sans conditionnement.
class UnconditionedResidualBlock(ResidualBlock):
    def forward(self, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        return super().forward(x)

# CNN résiduel ; l’option U-Net ajoute un encodeur-décodeur à deux résolutions réduites.
class CondModel(nn.Module):

    def __init__(
        self,
        image_channels: int,
        nb_channels: int,
        num_blocks: int,
        cond_channels: int,
        conditioning: str | None = "affine",
        unet: bool = False,
    ) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(
            cond_channels) if conditioning is not None else None
        block = (
            UnconditionedResidualBlock if conditioning is None
            else partial(CondResidualBlock, cond_channels=cond_channels, conditioning=conditioning)
        )

        # Image [B,image_channels,H,W] vers les caractéristiques [B,C,H,W].
        self.conv_in = nn.Conv2d(
            image_channels, nb_channels, kernel_size=3, padding=1)

        self.unet = unet
        bottleneck_channels = 2 * nb_channels if unet else nb_channels
        self.blocks = nn.ModuleList([
            block(bottleneck_channels)
            for _ in range(num_blocks)
        ])

        if unet:

            # Encodeur : résolutions H×W, H/2×W/2 puis H/4×W/4 pour des tailles divisibles par 4.
            self.encoder_full = block(nb_channels)

            self.down_full = nn.Conv2d(
                nb_channels, bottleneck_channels,
                kernel_size=3, stride=2, padding=1
            )

            self.encoder_half = block(bottleneck_channels)

            self.down_half = nn.Conv2d(
                bottleneck_channels, bottleneck_channels,
                kernel_size=3, stride=2, padding=1
            )

            # Décodeur : fusion des caractéristiques remontées et des connexions de l’encodeur.
            self.merge_half = nn.Conv2d(
                2 * bottleneck_channels, bottleneck_channels,
                kernel_size=3, padding=1
            )

            self.decoder_half = block(bottleneck_channels)

            self.merge_full = nn.Conv2d(
                bottleneck_channels + nb_channels, nb_channels,
                kernel_size=3, padding=1
            )

            self.decoder_full = block(nb_channels)

        self.conv_out = nn.Conv2d(
            nb_channels, image_channels,
            kernel_size=3, padding=1
        )

    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:

        # Le même embedding du bruit conditionne tous les blocs.
        cond = self.noise_emb(c_noise) if self.noise_emb is not None else None

        x = self.conv_in(noisy_input)

        if self.unet:

            skip_full = self.encoder_full(
                x, cond)
            skip_half = self.encoder_half(
                self.down_full(skip_full), cond)

            x = self.down_half(skip_half)

        # Sans U-Net, tous les blocs gardent la résolution initiale ; sinon ils sont au goulot.
        for block in self.blocks:
            x = block(x, cond)

        if self.unet:

            x = F.interpolate(x, size=skip_half.shape[-2:], mode="nearest")

            x = self.merge_half(torch.cat((x, skip_half), dim=1))
            x = self.decoder_half(x, cond)

            x = F.interpolate(x, size=skip_full.shape[-2:], mode="nearest")

            x = self.merge_full(torch.cat((x, skip_full), dim=1))
            x = self.decoder_full(x, cond)

        # F_theta prédit un tenseur de même forme que l’image d’entrée.
        return self.conv_out(x)
