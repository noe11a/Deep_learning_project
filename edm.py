"""Bruitage des images et coefficients de EDM"""

import torch


# Tire un niveau de bruit par image (loi log-normale)
def sample_sigma(images: torch.Tensor) -> torch.Tensor:

    normal = torch.randn(  # N(0, 1)
        images.shape[0], device=images.device, dtype=images.dtype)  # image.shape[0] prend taille B dans [B, 1, 32, 32]
    log_sigma = 1.2 * normal - 1.2  # N(-1.2, 1.2²)
    sigma = log_sigma.exp().clip(0.002, 80.0)

    return sigma
# device = images.device (tenseur au mm endroit) ; images.dtype mm type numérique que les imgs


# Application du bruit aux pixels, Création des img bruitée
def add_noise(images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:

    # tirages selon loi normale ( nv tenseur de mm forme, type et mm device,)
    epsilon = torch.randn_like(images)
    # sigma règle amplitude (avec broadcasting)
    return images + sigma.view(-1, 1, 1, 1) * epsilon


# Calcule les coefficients EDM pour chaque niveau de bruit du batch
# sigma : dispersion du bruit ;
# sigma_data : dispersion des val de pixels des imgs préparées
def edm_coefficients(sigma: torch.Tensor, sigma_data: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    variance = sigma**2 + sigma_data**2
    std = variance.sqrt()
    # entrée de F (échelle) :
    c_in = 1 / std
    # remet F échelle de l'img :
    c_out = sigma * sigma_data / std
    # part de x conservé dans debruiteur (bruit faible 1 et invers):
    c_skip = sigma_data**2 / variance
    # transforme niveau bruit pr NoiseEmbedding
    c_noise = sigma.log() / 4

    return (
        c_in.view(-1, 1, 1, 1),
        c_out.view(-1, 1, 1, 1),
        c_skip.view(-1, 1, 1, 1),
        c_noise,
    )
