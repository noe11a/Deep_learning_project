"""Trace les courbes de loss d'une ou plusieurs expériences.

Exemple : python plot_losses.py --run baseline=results/baseline_seed42_ep20/loss.csv
                               --run conditioned=results/conditioned_seed42_ep20/loss.csv
                               --output results/compare_losses.png
"""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True,
                        help="nom=chemin/vers/loss.csv (répéter --run)")
    parser.add_argument("--output", type=Path, default=Path("results/compare_losses.png"))
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(8, 5))
    for item in args.run:
        if "=" not in item:
            parser.error("--run doit suivre la forme nom=chemin/loss.csv")
        name, filename = item.split("=", 1)
        with open(filename, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        epochs = [int(row["epoch"]) for row in rows]
        train = [float(row["train_loss"]) for row in rows]
        valid = [float(row["valid_loss"]) for row in rows]
        (line,) = ax.plot(epochs, valid, label=f"{name} — validation")
        ax.plot(epochs, train, linestyle="--", alpha=0.6,
                color=line.get_color(), label=f"{name} — train")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE EDM sur la cible normalisée")
    ax.set_title("Comparaison des apprentissages")
    ax.legend()
    ax.grid(alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()