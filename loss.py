"""Fonction de perte sur l'entraînement du réseau de débruitage EDM."""
import torch
from torch import nn
from torch.nn import functional as F

from edm import add_noise, edm_coefficients, sample_sigma

# MSE entre predict et cible edm 
def edm_loss(model: nn.Module, clean_images: torch.Tensor, sigma_data: float ) -> torch.Tensor:
    # un niveau de bruit par image
    sigma = sample_sigma(clean_images)
    noisy_images = add_noise(clean_images, sigma)
    
    #coeff de préconditionnement EDM
    c_in, c_out, c_skip, c_noise = edm_coefficients(sigma, sigma_data)
    
    #prédiction du réseau sur l'entrée préconditionnée
    prediction = model(c_in * noisy_images, c_noise)

    # cible obtenue à partir de la paramétrisation de D_theta
    target = (clean_images - c_skip * noisy_images) / c_out
    
    return F.mse_loss(prediction, target)
