"""Fonction de perte sur l'entraînement du réseau de débruitage EDM."""
import torch
from torch import nn
from torch.nn import functional as F

from edm import add_noise, edm_coefficients, sample_sigma

# MSE entre predict et cible edm 
# model = réseau predict la contrib au débruitage; clean_imgs : lot FashionMNIST ; sigma_data : écart type des pixels vs les clean
def edm_loss(model: nn.Module, clean_images: torch.Tensor, sigma_data: float ) -> torch.Tensor:
    sigma = sample_sigma(clean_images)
    # x du cours (clean images = y)
    noisy_images = add_noise(clean_images, sigma)
    c_in, c_out, c_skip, c_noise = edm_coefficients(sigma, sigma_data)

    # predict dans le débruiteur complet : forward du réseau
    # avec img bruitée à l'échelle c_in + nv de bruit + embedding de c_noise
    # convolutions poursuivent sans ce vecteur (mais c_in déjà modif entrée)
    prediction = model(c_in * noisy_images, c_noise)
    target = (clean_images - c_skip * noisy_images) / c_out
    # predict - cible pr chaque pixel, au carré puis moyenne (utilisé par train.py)
    return F.mse_loss(prediction, target)
