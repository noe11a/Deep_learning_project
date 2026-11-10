"""Entraîne le modèle EDM sur FashionMNIST"""

import argparse
import csv
import math
from pathlib import Path

import torch

from data import load_dataset_and_make_dataloaders
from loss import edm_loss
from model import Model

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
def validate(model, loader, sigma_data, device):
    model.eval()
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
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs et --batch-size doivent être positifs.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate doit être un nombre fini et positif.")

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
        "nb_channels": 32,
        "num_blocks": 3,
        "cond_channels": 32,
    }
    model = Model(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    loss_path = args.output_dir / "loss.csv"
    checkpoint_path = args.output_dir / "baseline.pt"
    with loss_path.open("w", newline="", encoding="utf-8") as loss_file:
        writer = csv.writer(loss_file)
        writer.writerow(["epoch", "train_loss", "valid_loss"])

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, loaders.train, optimizer, sigma_data, device)
            valid_loss = validate(model, loaders.valid, sigma_data, device)
            print(
                f"Époque {epoch}/{args.epochs} | "
                f"entraînement : {train_loss:.5f} | validation : {valid_loss:.5f}"
            )
            writer.writerow([epoch, train_loss, valid_loss])
            loss_file.flush()

            # sampler pourra recréer Model et retrouver l'échelle des données.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "sigma_data": sigma_data,
                    "image_size": info.image_size,
                    "epoch": epoch,
                },
                checkpoint_path,
            )

    print(f"Loss : {loss_path} | Checkpoint : {checkpoint_path}")


if __name__ == "__main__":
    main()
