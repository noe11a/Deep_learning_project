"""python plot_losses.py results/baseline results/additive results/affine"""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_label(run, runs):
    """Inclure le parent si on compare deux expériences nommées 'affine'."""
    return str(run) if sum(Path(r).name == run.name for r in runs) > 1 else run.name


def plot_losses(runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for run in runs:
        run = Path(run)
        with (run / "loss.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Aucune epoch dans {run}")
        epochs = [int(row["epoch"]) for row in rows]
        for ax, key in zip(axes, ("train_loss", "valid_loss")):
            ax.plot(epochs, [float(row[key]) for row in rows], label=run_label(run, runs))
    for ax, title in zip(axes, ("Entraînement : bruit aléatoire", "Validation : bruit fixé")):
        ax.set(title=title, xlabel="Epoch", ylabel="MSE cible EDM (plus bas = mieux)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Dossiers contenant loss.csv")
    parser.add_argument("--output", type=Path, default=Path("results/comparison/losses.png"))
    args = parser.parse_args()
    plot_losses(args.runs, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
