"""Génère des images avec le modèle EDM entraîné et sauvegarde le débruitage."""

from torchvision.utils import make_grid, save_image
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import make_grid

from edm import edm_coefficients
from model import Model
from pathlib import Path
import matplotlib


# -----------------------------------------------------------------------------
# Recharge model entrainé (baseline.pt de train.py)
# -----------------------------------------------------------------------------


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # Recréer le réseau avec la configuration sauvegardée
    # Model(...) recup la structure du reseau
    model = Model(**checkpoint["model_config"]).to(device)
    # charge les poids appris
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    sigma_data = float(checkpoint["sigma_data"])
    image_size = checkpoint["image_size"]
    image_channels = checkpoint["model_config"]["image_channels"]
    return model, sigma_data, image_size, image_channels


# -----------------------------------------------------------------------------
# Construit Debruiteur
# -----------------------------------------------------------------------------


@torch.no_grad()
def denoise(model, x, sigma, sigma_data):
    """
    Estime les images propres à partir des images bruitées.

    model      : réseau entraîné, préalablement placé en mode eval().
    x          : images bruitées de forme [B, C, H, W].
    sigma      : niveau positif commun au batch ou vecteur [B].
    sigma_data : écart-type des données utilisé pendant l'entraînement.

    Retour : estimation des images propres, de même forme que x.
    """

    # Convertir sigma en tenseur, au même endroit et avec le même
    # type numérique que les images
    sigma = torch.as_tensor(
        sigma,
        device=x.device,
        dtype=x.dtype,
    )
    sigma = torch.broadcast_to(sigma, (x.shape[0],))

    # c_noise utilise log(sigma), qui demande un sigma positif
    if not torch.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError(" sigmas doivent être finis et positifs")

    c_in, c_out, c_skip, c_noise = edm_coefficients(sigma, sigma_data)

    '''  D(x, sigma) = c_skip * x + c_out * F(c_in * x, c_noise) '''

    # calcul la prédiction du reseau F_theta :

    network_input = c_in * x  # Le broadcasting applique son coefficient à tous ses pixels
    F_theta = model(network_input, c_noise)

    # Calcul de l'estimation propre D(x, sigma)

    D_theta = c_skip * x + c_out * F_theta

    return D_theta

# -----------------------------------------------------------------------------
# Sigma schedule
# -----------------------------------------------------------------------------


def build_sigma_schedule(steps, rho=7, sigma_min=2e-3, sigma_max=80):
    """Fonction donnée dans instructions.ipynb"""
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + torch.linspace(0, 1, steps)
              * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas

# Generation d'image avec la fonction d'euler et effet de sigma


@torch.no_grad()
def sample(model, sigma_data, image_size, image_channels, device,
           n_images=8, steps=50):
    """Repris de instructions.ipynb 
    Renvoie les images finales, les états intermédiaires et leurs titres"""
    torch.manual_seed(42)

    # Construit une sequence de bruit decroissant (80 -> 0.002)
    sigmas = build_sigma_schedule(steps=steps, rho=7).to(device)

    # 8 images de bruit pure
    # n_images permet aussi de choisir un autre nombre d'images au lancement.
    x = torch.randn(
        n_images, image_channels, image_size, image_size, device=device,
    ) * sigmas[0]

    # Sauvegarder le bruit initial
    snapshots = [x.detach().cpu().clone()]
    snapshot_titles = [f"Départ — σ = {sigmas[0].item():.2f}"]

    # Numéros des mises à jour à conserver, comptés à partir de 1
    # Tous les 10 pas, et toujours le dernier même si steps n'est pas multiple de 10
    steps_to_save = set(range(10, steps + 1, 10)) | {steps}

    model.eval()

    for i, sigma in enumerate(sigmas):
        # prediction de l'image denoised
        x_denoised = denoise(model, x, sigma, sigma_data)

        if i < len(sigmas) - 1:
            sigma_next = sigmas[i + 1]
        else:
            sigma_next = 0

        # mise a jour d'Euler (calcul de la prochaine image ):
        d = (x - x_denoised) / sigma
        x = x + d * (sigma_next - sigma)

        # i commence à 0 ; le numéro de la mise à jour commence à 1
        step_number = i + 1
        if step_number in steps_to_save:
            snapshots.append(x.detach().cpu().clone())
            snapshot_titles.append(
                f"Après {step_number} étapes — σ = {float(sigma_next):.3f}"
            )

    generated_images = x.detach().cpu()
    return generated_images, snapshots, snapshot_titles


def save_results(generated_images, snapshots, snapshot_titles, output_dir):
    """Sauvegarde les images finales et la progression du débruitage."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Conversion de [-1, 1] vers [0, 1] uniquement pour affichage
    final_images = (generated_images.detach().cpu().clamp(-1, 1) + 1) / 2

    save_image(
        final_images,
        output_dir / "generated_images.png",
        nrow=4,
    )

    # sauvgarde les etapes de debruitage
    fig, axes = plt.subplots(
        len(snapshots), 1,
        figsize=(6, 1.3 * len(snapshots)),
        squeeze=False,
    )

    for ax, batch, title in zip(axes[:, 0], snapshots, snapshot_titles):

        images = batch[:4].detach().cpu()  # affiche 4 premières img

        images = (images.clamp(-1, 1) + 1) / 2

        grid = make_grid(images, nrow=4)

        ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "denoising_steps.png", dpi=150)
    plt.close(fig)


def main():

    # Trouver le dossier contenant sample.py pour y chercher les fichiers par défaut
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=project_dir / "results" / "baseline.pt")
    parser.add_argument("--output-dir", type=Path,
                        default=project_dir / "results" / "sampling")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--n-images", type=int, default=8)

    args = parser.parse_args()
    if args.steps < 2 or args.n_images < 1:
        parser.error("--steps doit être au moins 2 et --n-images au moins 1.")

    # Même périphérique que dans le notebook.
    device = torch.device("cpu")
    model, sigma_data, image_size, image_channels = load_model(
        args.checkpoint, device,
    )
    generated_images, snapshots, snapshot_titles = sample(
        model, sigma_data, image_size, image_channels, device,
        n_images=args.n_images, steps=args.steps,
    )
    save_results(generated_images, snapshots, snapshot_titles, args.output_dir)


if __name__ == "__main__":
    main()
