"""Bruitage des images et coefficients de EDM"""

import torch


# tire une intensité de bruit pour chaque image
def sample_sigma(images: torch.Tensor) -> torch.Tensor:
    # tire nbr aléatoire = au nbr img, suivent une moyenne 0 et un écart type 1
    # device = cpu (tenseur au mm endroit) ; mm type numérique que les imgs
    normal = torch.randn(images.shape[0], device=images.device, dtype=images.dtype)
    # log normale de la transformation nrml standard en normal moyenne -1.2; écart type 1.2 (dans instructions)
    return (1.2 * normal - 1.2).exp().clamp(2e-3, 80.0)


# application du bruit tiré aux pixels
def add_noise(images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    # nv tenseur de mm forme, type et mm device, 
	# tirages indé suivent loi normale std
    epsilon = torch.randn_like(images)
    # sigma règle amplitude (avec broadcasting)
    return images + sigma[:, None, None, None] * epsilon


# sigma : dispersion du bruit ; 
# sigma_data : dispersion des val de pixels des imgs préparées
def edm_coefficients( sigma: torch.Tensor, sigma_data: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    variance = sigma.square() + sigma_data**2
    std = variance.sqrt()
    # entrée de F (échelle) :
    c_in = 1 / std
    # part de x dans estim finale (bruit faible 1 et invers) :
    c_out = sigma * sigma_data / std 
    # remet F échelle de l'img :
    c_skip = sigma_data**2 / variance
    c_noise = sigma.log() / 4
    
    return (
        c_in[:, None, None, None],
        c_out[:, None, None, None],
        c_skip[:, None, None, None],
        c_noise,
    )
