"""Entraîne le modèle EDM sur FashionMNIST"""
# sauvegarde des épochs séparées

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from data import load_dataset_and_make_dataloaders
from loss import edm_loss
from model import Model
from model_cond import CondModel

# MAJ des poids sur données train
# 1 epoch = 50000 imgs train (1563 batches)
# model : img bruit -> predict -> contrib à reconstruct ; loader : à chaque tour un batch + étiquettes (ignorées);
# optimizer Adam (model.parameters) : taux d'apprentissage de 0.001 (grad du lot + moyennes pour ajust param)
def train_epoch(model, loader, optimizer, sigma_data, device):
    model.train()
    total_loss = 0.0
    total_images = 0

    for images, _ in loader:
        images = images.to(device)
        # efface grad du batch d'avant :
        optimizer.zero_grad()
        # fabrique imgs bruitées, appelle réseau, calcule cibles EDM, mesure MSE :
        loss = edm_loss(model, images, sigma_data)
        # ici juste val de la perte : (loss reste le tenseur)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError("La loss d'entraînement n'est pas finie.")
        # calcule grad pour chaque param :
        loss.backward()
        # MAJ avec chaque grad de loss.backward :
        optimizer.step()

        # pondère le lot par sa taille (compris le dernier lot)
        total_loss += loss_value * images.shape[0]
        total_images += images.shape[0]

    return total_loss / total_images

# vérif après chaque époch sur 10000imgs (mm calcul par img)
@torch.no_grad()
def validate(model, loader, sigma_data, device, seed=1234):
    # fixer le bruit de valid pour les courbes compatibles
    model.eval()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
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

    output_dir = args.output_dir or (
        Path("results")
        / f"{args.architecture}_seed{args.seed}_ep{args.epochs}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            f"Le dossier {output_dir} n'est pas vide. "
            "Choisissez un autre dossier pour éviter d'écraser une expérience."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Appareil utilisé : {device}")
    loaders, info = load_dataset_and_make_dataloaders(
        dataset_name="FashionMNIST",
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
    )
    sigma_data = float(info.sigma_data)
    model_config = {
        "image_channels": info.image_channels,
        "nb_channels": args.nb_channels,
        "num_blocks": args.num_blocks,
        "cond_channels": args.cond_channels,
    }
    model_cls = Model if args.architecture == "baseline" else CondModel
    model = model_cls(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + 100)

    config = {
        "architecture": args.architecture,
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


    with (output_dir / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "valid_loss"])
        for epoch in range(1, args.epochs + 1):
            tr = train_epoch(model, loaders.train, optimizer, sigma_data, device)
            va = validate(model, loaders.valid, sigma_data, device, seed=args.seed + 200)
            writer.writerow([epoch, tr, va])
            f.flush()
            checkpoint = {
                "architecture": args.architecture,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "sigma_data": sigma_data,
                "image_size": int(info.image_size),
                "epoch": epoch,
                "seed": args.seed,
            }
            torch.save(checkpoint, output_dir / f"epoch_{epoch:03d}.pt")
            print(f"[{args.architecture}] epoch {epoch}/{args.epochs} "
                  f"train={tr:.5f} valid={va:.5f}")
    print(f"Résultats enregistrés dans : {output_dir}")

if __name__ == "__main__":
    main()
