''' Calcul de :
MSE EDM : apprentissage de la fonction cible (F_theta(c_in x, c_noise) VS F_target (plus faible = mieux))
MSE et PSNR : qualité du débruitage : (D_theta(y +sigma_eps; sigma) VS y) à pqartir d'une vraie img bruitée, le modèle trouve correct l'image d'origine (PSNR élevé)
FID : qualité de génération : les imgs entièrement générées par le modèle ressemblent aux véritables img du dataset (p_generated VS p_data)
'''
# Outils de mesure et fonctions partagées avec entraînement/génération.
import argparse
import json
import math
from pathlib import Path
import time
import torch
import numpy as np
import hashlib
from torch.utils.data import DataLoader, Subset
from data import load_dataset
from sample import build_sigma_schedule, denoise, load_model, sample
from train import validate


@torch.no_grad()
def denoising_metrics(model, loader, sigma_data, device, sigmas, seed, detail_path=None):
    """Mesurer la reconstruction à chaque sigma, sans modifier les poids."""
    model.eval()
    results = []
    details = {}
    for sigma in sigmas:
        # Repartir du même bruit pour chaque sigma et chaque modèle.
        # Seule son amplitude change avec sigma.
        rng = torch.Generator(device=device).manual_seed(seed)
        squared_error, pixels = 0.0, 0
        per_image, labels = [], []
        for images, target in loader:
            images = images.to(device)
            noise = torch.randn(images.shape, device=device, generator=rng)
            prediction = denoise(model, images + sigma * noise, sigma, sigma_data)
            if detail_path is not None and not per_image:
                from torchvision.utils import save_image
                grid = torch.cat([images[:8], (images + sigma * noise)[:8], prediction[:8]])
                save_image((grid.clamp(-1, 1) + 1) / 2,
                           detail_path.parent / f"reconstruction_sigma_{sigma}.png", nrow=8)
            errors = (prediction - images).double().square()
            per_image.append(errors.flatten(1).mean(1).cpu().numpy())
            labels.append(target.numpy())
            squared_error += errors.sum().item()
            pixels += images.numel()
        # Moyenne sur tous les pixels de toutes les images, et non sur les lots.
        mse = squared_error / pixels
        # PSNR global, plage = 2 (pixels dans [-1,1]), sans clipping.
        results.append({"sigma": sigma, "mse": mse,
                        "psnr_db": 10 * math.log10(4 / max(mse, 1e-30))})
        details[f"mse_{sigma}"] = np.concatenate(per_image)
        details["labels"] = np.concatenate(labels)
    if detail_path is not None:
        np.savez_compressed(detail_path, **details)
    return results


def fid_input(images):
    """Adapter les images au format attendu par Inception pour le FID."""
    # Même traitement réelles/générées ; padding conservé, gris répété en RGB.
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).repeat(1, 3, 1, 1)


def main():
    # 1. Lire les options : checkpoint, taille d'évaluation et paramètres Euler.
    # --sigmas concerne la reconstruction ; --sigma-min/max le sampling FID.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Checkpoint contenant le type de modèle et son conditionnement.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--n-images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--rho", type=float, default=7.)
    parser.add_argument("--sigma-min", type=float, default=0.002)
    parser.add_argument("--sigma-max", type=float, default=80.)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.05, 0.2, 0.5, 1., 5.])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fid", action="store_true", help="Nécessite torchmetrics et torch-fidelity ; téléchargement initial Inception")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    # 2. Valider les paramètres, choisir CPU/GPU et éviter tout écrasement.
    if not 2 <= args.n_images <= 10000 or args.batch_size < 1:
        parser.error("2 <= n-images <= 10000 et batch-size >= 1 requis.")
    if any(not math.isfinite(s) or s <= 0 for s in args.sigmas):
        parser.error("Les sigmas doivent être finis et positifs.")
    try:
        build_sigma_schedule(args.steps, args.rho, args.sigma_min, args.sigma_max)
    except ValueError as error:
        parser.error(str(error))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé, mais indisponible.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    output = args.output_dir or args.checkpoint.parent / "evaluation"
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} non vide : utilisez un autre --output-dir.")
    # 3. Charger Inception uniquement si le FID est demandé.
    # Poids téléchargés une seule fois puis conservés dans data/torch_hub.
    # Sans --fid, seules les métriques de débruitage sont calculées.
    fid = None
    if args.fid:
        torch.hub.set_dir(str((args.data_dir / "torch_hub").resolve()))
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
            fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device).set_dtype(torch.float64)
        except ImportError as error:
            parser.error(f"Installer torchmetrics et torch-fidelity pour --fid : {error}")
    # 4. Recharger le réseau et retrouver le split de validation de l'expérience.
    # Prendre les mêmes premières images du split pour tous les modèles.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    split_seed = checkpoint.get("config", {}).get("split_seed", 42)
    model, sigma_data, size, channels = load_model(args.checkpoint, device)
    _, valid, _ = load_dataset("FashionMNIST", args.data_dir, split_seed=split_seed)
    if args.split == "test":
        from torchvision.datasets import FashionMNIST
        valid = FashionMNIST(args.data_dir, train=False, download=True, transform=valid.dataset.transform)
    loader = DataLoader(Subset(valid, range(args.n_images)), batch_size=args.batch_size, shuffle=False)
    start = time.perf_counter()
    # 5. Décrire le protocole pour pouvoir vérifier/reproduire la comparaison.
    architecture = checkpoint.get("architecture", "baseline")
    model_config = checkpoint["model_config"]
    metrics = {"checkpoint": str(args.checkpoint.resolve()), "epoch": checkpoint.get("epoch"),
               "architecture": architecture, "unet": model_config.get("unet", False),
               "conditioning": model_config.get("conditioning", "affine") if architecture == "conditioned" else None,
               "model_config": model_config, "sigma_data": sigma_data,
               "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               "protocol": {"split": args.split, "dataset": "FashionMNIST", "split_seed": split_seed,
                   "n_images": args.n_images, "batch_size": args.batch_size, "seed": args.seed,
                   "steps": args.steps, "rho": args.rho, "sigma_min": args.sigma_min,
                   "sigma_max": args.sigma_max, "sigmas": args.sigmas,
                   "fid_features": 2048 if args.fid else None,
                   "fid_preprocessing": "padded32_uint8_rgb" if args.fid else None},
               "device": str(device), "torch_version": str(torch.__version__)}
    # 6. Calculer les erreurs de débruitage, sur des images réelles bruitées.
    # MSE plus basse = mieux ; PSNR plus haut = mieux.
    # pour le MSE EDM : validate dans train.py
    metrics["edm_mse"] = validate(model, loader, sigma_data, device, seed=args.seed)
    output.mkdir(parents=True, exist_ok=True)
    metrics["denoising"] = denoising_metrics(model, loader, sigma_data, device, args.sigmas, args.seed, output / "per_image.npz")
    metrics["fid"] = None
    # 7. FID optionnel : comparer les distributions réelles et générées.
    # Il ne compare pas chaque image générée à une image réelle correspondante.
    if fid is not None:
        if channels != 1:
            parser.error("Ce protocole est prévu pour FashionMNIST en niveaux de gris.")
        # Accumuler les caractéristiques Inception des images réelles.
        for images, _ in loader:
            fid.update(fid_input(images.to(device)), real=True)
        # Générer de nouvelles images par lots pour limiter la mémoire utilisée.
        # seed + offset donne des bruits distincts entre lots et identiques
        # entre modèles lorsque les options d'évaluation sont les mêmes.
        for offset in range(0, args.n_images, args.batch_size):
            count = min(args.batch_size, args.n_images - offset)
            generated, _, _ = sample(model, sigma_data, size, channels, device,
                n_images=count, steps=args.steps, seed=args.seed + offset,
                rho=args.rho, sigma_min=args.sigma_min, sigma_max=args.sigma_max)
            fid.update(fid_input(generated.to(device)), real=False)
            print(f"FID : {offset + count}/{args.n_images}", flush=True)
        # Calculer une seule distance à partir de l'ensemble des deux échantillons.
        metrics["fid"] = float(fid.compute())

    # 8. Enregistrer toutes les mesures et le protocole dans un seul JSON.
    # fid reste null si --fid n'a pas été demandé.
    metrics["evaluation_seconds"] = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Résultats : {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
