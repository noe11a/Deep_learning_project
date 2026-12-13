"""Entraîne le modèle EDM sur FashionMNIST"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from data import load_dataset_and_make_dataloaders
from loss import edm_loss
from model import Model, ResidualBlock
from model_cond import CondModel, CondResidualBlock

# Une époque d’apprentissage sur les lots d’entraînement.
def train_epoch(model, loader, optimizer, sigma_data, device):
    model.train()
    total_loss = 0.0
    total_images = 0

    for images, _ in loader:
        images = images.to(device)
        # Remettre à zéro les gradients du lot précédent.
        optimizer.zero_grad()
        # Forward : bruitage, prédiction du réseau et MSE sur la cible EDM.
        loss = edm_loss(model, images, sigma_data)
        # Lire la valeur de la loss sans détacher le calcul utilisé par backward.
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError("La loss d'entraînement n'est pas finie.")
        # Backward : calculer les gradients de la loss.
        loss.backward()
        # Adam met à jour les paramètres à partir des gradients.
        optimizer.step()

        # Pondérer par la taille du lot pour obtenir la moyenne par image.
        total_loss += loss_value * images.shape[0]
        total_images += images.shape[0]

    return total_loss / total_images

# no_grad évite de construire le graphe de gradients pendant la validation.
@torch.no_grad()
def validate(model, loader, sigma_data, device, seed=1234):
    # eval utilise les statistiques de BatchNorm apprises, sans les mettre à jour.
    model.eval()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    # Réutiliser les mêmes tirages pour comparer les époques, sans perturber le RNG d’entraînement.
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        total_loss = 0.0
        total_images = 0

        for images, _ in loader:
            images = images.to(device)
            loss = edm_loss(model, images, sigma_data)
            total_loss += loss.item() * images.shape[0]
            total_images += images.shape[0]

    return total_loss / total_images

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("baseline","conditioned"), default="baseline")
    parser.add_argument("--conditioning", choices=("affine", "additive"), default=None,
                        help="Avec --architecture conditioned (affine par défaut).")
    parser.add_argument("--unet", action="store_true",
                        help="Active le U-Net avec baseline (sans conditionnement) ou conditioned.")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--zero-init", action="store_true", help="Initialiser conv2 et conv_out à zéro.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nb-channels", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--cond-channels", type=int, default=32)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device",choices=("auto", "cpu", "cuda"),default="auto")
    args = parser.parse_args()
    torch.manual_seed(args.seed + 100)


    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs et --batch-size doivent être positifs.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate doit être un nombre fini et positif.")
    if args.nb_channels < 1 or args.num_blocks < 1 or args.cond_channels < 2 or args.cond_channels % 2:
        parser.error("Canaux/blocs positifs ; --cond-channels doit être pair et >= 2.")
    if args.architecture == "baseline" and args.conditioning is not None:
        parser.error("--conditioning s'utilise avec --architecture conditioned.")
    conditioning = (args.conditioning or "affine") if args.architecture == "conditioned" else None
    variant = conditioning or "baseline"
    if args.unet:
        variant = f"unet_{variant}"

    output_dir = args.output_dir or (
        Path("results")
        / f"{variant}_seed{args.seed}_ep{args.epochs}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            f"Le dossier {output_dir} n'est pas vide. "
            "Choisissez un autre dossier pour éviter d'écraser une expérience."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
        
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé, mais indisponible.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    print(f"Appareil utilisé : {device}")
    # Données : split fixe et estimation de sigma_data sur les images d’entraînement.
    loaders, info = load_dataset_and_make_dataloaders(
        dataset_name="FashionMNIST",
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
        split_seed=args.split_seed,
        shuffle_seed=args.seed,
    )
    sigma_data = float(info.sigma_data)
    # Modèle : baseline, CNN conditionné ou U-Net.
    model_config = {
        "image_channels": info.image_channels,
        "nb_channels": args.nb_channels,
        "num_blocks": args.num_blocks,
        "cond_channels": args.cond_channels,
    }
    model_cls = CondModel if args.unet or conditioning is not None else Model
    if model_cls is CondModel:
        model_config["conditioning"] = conditioning
    if args.unet:
        # Le sampler reconstruit le U-Net à partir de la configuration du checkpoint.
        model_config["unet"] = True
    model = model_cls(**model_config).to(device)
    # Initialisation optionnelle des convolutions de sortie à zéro.
    if args.zero_init:
        # L'initialisation à zéro s'applique aussi aux blocs du U-Net hors du goulot.
        blocks = (
            (block for block in model.modules()
             if isinstance(block, (ResidualBlock, CondResidualBlock)))
            if args.unet else model.blocks
        )
        for layer in [model.conv_out, *(block.conv2 for block in blocks)]:
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
    # Optimiseur et bruit d’entraînement, indépendants de la taille du réseau.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    # Même suite de bruits d'entraînement indépendamment du nombre de paramètres.
    torch.manual_seed(args.seed + 1000)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + 1000)

    # Sauvegarder les hyperparamètres utilisés par cette expérience.
    config = {
        "architecture": args.architecture,
        "variant": variant,
        "split_seed": args.split_seed,
        "zero_init": args.zero_init,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "torch_version": str(torch.__version__),
        "model_config": model_config,
        "sigma_data": sigma_data,
        "image_size": info.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "optimizer": "Adam",
        "seed": args.seed,
        "validation_seed": args.seed + 200,
        "dataset": "FashionMNIST",
        "device": str(device),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config,indent=2, ensure_ascii=False), encoding="utf-8"
    )


    best_loss = float("inf")
    start = time.perf_counter()
    with (output_dir / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "valid_loss", "epoch_seconds"])
        # Entraînement et validation à chaque époque.
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            tr = train_epoch(model, loaders.train, optimizer, sigma_data, device)
            va = validate(model, loaders.valid, sigma_data, device, seed=args.seed + 200)
            if not math.isfinite(va):
                raise RuntimeError("La loss de validation n'est pas finie.")
            writer.writerow([epoch, tr, va, time.perf_counter() - epoch_start])
            f.flush()
            # Conserver chaque époque et sélectionner best.pt sur la loss de validation.
            checkpoint = {
                "architecture": args.architecture,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "sigma_data": sigma_data,
                "image_size": int(info.image_size),
                "epoch": epoch,
                "seed": args.seed,
                "config": config,
                "valid_loss": va,
            }
            torch.save(checkpoint, output_dir / f"epoch_{epoch:03d}.pt")
            torch.save(checkpoint, output_dir / "last.pt")
            if va < best_loss:
                best_loss = va
                best_epoch = epoch
                torch.save(checkpoint, output_dir / "best.pt")
                # Référence propre à cette expérience, sans toucher results/baseline.pt existant.
                torch.save(checkpoint, output_dir / f"{variant}.pt")
            print(f"[{variant}] epoch {epoch}/{args.epochs} "
                  f"train={tr:.5f} valid={va:.5f}")
    (output_dir / "metrics.json").write_text(json.dumps({
        "best_epoch": best_epoch, "best_valid_loss": best_loss,
        "last_train_loss": tr, "last_valid_loss": va,
        "training_seconds": time.perf_counter() - start,
        "num_parameters": config["num_parameters"],
    }, indent=2), encoding="utf-8")
    print(f"Résultats enregistrés dans : {output_dir}")

if __name__ == "__main__":
    main()
