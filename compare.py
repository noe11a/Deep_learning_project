"""Rassembler les résultats de plusieurs entraînements pour les comparer.

Entrée : les dossiers d'expériences créés par train.py.
1. Lire les configurations et les métriques déjà calculées par evaluate.py.
2. Vérifier que les évaluations utilisent le même protocole.
3. Produire losses.png (courbes) et summary.csv (paramètres et métriques).
4. Recharger chaque best.pt et générer une grille commune samples.png.


Le mode --losses-only lit uniquement les fichiers loss.csv.
"""

# Outils de lecture des résultats, génération et tracé sans fenêtre graphique.
import matplotlib.pyplot as plt
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


# =============================================================================
# TRACÉ DES COURBES DE PERTE (PLOT LOSSES)
# =============================================================================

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
            ax.plot(epochs, [float(row[key])
                    for row in rows], label=run_label(run, runs))
    for ax, title in zip(axes, ("Entraînement : bruit aléatoire", "Validation : bruit fixé")):
        ax.set(title=title, xlabel="Epoch",
               ylabel="MSE cible EDM (plus bas = mieux)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


# =============================================================================
# COMMANDE DE COMPARAISON DES EXPÉRIENCES
# =============================================================================

def main():
    # 1. Lire les options : expériences à comparer et réglages de la grille visuelle.
    # --evaluation-name désigne le sous-dossier écrit par evaluate.py.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+",
                        help="Dossiers des expériences")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/comparison"))
    parser.add_argument("--losses-only", action="store_true",
                        help="Tracer les courbes à partir de loss.csv uniquement.")
    parser.add_argument("--evaluation-name", default="evaluation")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-images", type=int, default=8)
    parser.add_argument("--device", choices=("auto",
                        "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(
            "Dossier de comparaison non vide ; choisissez un autre --output-dir.")
    if args.losses_only:
        output = args.output_dir / "losses.png"
        plot_losses(args.runs, output)
        print(f"Courbes de perte : {output}")
        return

    import torch
    from torchvision.utils import make_grid
    from sample import load_model, sample

    # 2. Vérifier les options de génération et choisir CPU/GPU.
    if args.steps < 2 or args.n_images < 1:
        parser.error("steps >= 2 et n-images >= 1 requis.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA demandé, mais indisponible.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    # 3. Construire une ligne de tableau par expérience.
    # metrics.json à la racine contient les résultats de l'entraînement.
    summaries, evaluations, configs = [], [], []
    for run in args.runs:
        metrics = json.loads(
            (run / "metrics.json").read_text(encoding="utf-8"))
        configs.append(json.loads(
            (run / "config.json").read_text(encoding="utf-8")))
        config = configs[-1]
        # Réunir identité, hyperparamètres, dimensions du réseau et pertes/temps.
        row = {"run": str(run),
               **{key: config[key] for key in ("variant", "epochs", "batch_size",
                                               "learning_rate", "seed", "split_seed", "zero_init")},
               **{key: config["model_config"][key] for key in
                   ("nb_channels", "num_blocks", "cond_channels")}, **metrics}
        # Ajouter les mesures de evaluate.py lorsqu'elles sont disponibles.
        # Le tableau et la grille doivent porter sur le même checkpoint best.pt.
        eval_path = run / args.evaluation_name / "metrics.json"
        if eval_path.exists():
            evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
            expected_hash = evaluation.get("checkpoint_sha256")
            matches = (expected_hash == hashlib.sha256((run / "best.pt").read_bytes()).hexdigest()
                       if expected_hash else Path(evaluation["checkpoint"]).resolve() == (run / "best.pt").resolve())
            if not matches:
                parser.error(
                    f"{eval_path} doit évaluer best.pt pour ce tableau.")
            evaluations.append(evaluation)
            row.update(edm_mse=evaluation["edm_mse"], fid=evaluation["fid"])
            for metric in evaluation["denoising"]:
                row[f"mse_sigma_{metric['sigma']}"] = metric["mse"]
                row[f"psnr_sigma_{metric['sigma']}_db"] = metric["psnr_db"]
        summaries.append(row)
    # 4. Contrôler la comparaison : même protocole d'évaluation obligatoire.
    # Les différences d'entraînement restent permises (pour vos expériences),
    # mais sont signalées afin d'identifier les paramètres qui ont changé.
    if evaluations and any(e["protocol"] != evaluations[0]["protocol"] for e in evaluations[1:]):
        parser.error(
            "Protocoles différents : utilisez les mêmes paramètres d'évaluation.")
    for key in ("split_seed", "batch_size", "epochs", "seed", "learning_rate", "zero_init"):
        if any(c.get(key) != configs[0].get(key) for c in configs[1:]):
            print(
                f"Attention : {key} varie. Comparaison non contrôlée sur ce paramètre.")
    for key in ("nb_channels", "num_blocks", "cond_channels"):
        if any(c["model_config"][key] != configs[0]["model_config"][key] for c in configs[1:]):
            print(f"Attention : {key} varie entre les architectures.")
    if len(evaluations) != len(args.runs):
        print("Évaluations manquantes : cellules de métriques laissées vides dans le CSV.")
    # 5. Enregistrer les courbes train/validation et le tableau récapitulatif.
    # Une colonne absente d'une expérience est laissée vide dans le CSV.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_losses(args.runs, args.output_dir / "losses.png")
    columns = list(dict.fromkeys(k for row in summaries for k in row))
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summaries)
    # 6. Générer une ligne d'images par modèle, avec les mêmes seed et schedule.
    # Le clipping et la conversion [-1,1] -> [0,1] servent seulement à l'affichage.
    fig, axes = plt.subplots(len(args.runs), 1, figsize=(
        10, 2 * len(args.runs)), squeeze=False)
    for run, ax in zip(args.runs, axes[:, 0]):
        model, sigma, size, channels = load_model(run / "best.pt", device)
        images, _, _ = sample(model, sigma, size, channels, device,
                              n_images=args.n_images, steps=args.steps, seed=args.seed)
        grid = make_grid((images.clamp(-1, 1) + 1) / 2, nrow=args.n_images)
        ax.imshow(grid.permute(1, 2, 0).numpy())
        ax.set_title(run_label(run, args.runs))
        ax.axis("off")
    fig.suptitle(
        f"Même bruit initial : seed={args.seed}, Euler={args.steps} étapes, rho=7")
    fig.tight_layout()
    fig.savefig(args.output_dir / "samples.png", dpi=160)
    plt.close(fig)
    # 7. Garder la provenance et les réglages de cette comparaison visuelle.
    # Les réglages du FID sont, eux, dans les fichiers d'évaluation lus plus haut.
    (args.output_dir / "comparison_config.json").write_text(json.dumps({
        "runs": [str(r.resolve()) for r in args.runs], "checkpoint": "best.pt",
        "steps": args.steps, "seed": args.seed, "n_images": args.n_images,
        "device": str(device), "evaluation_name": args.evaluation_name,
    }, indent=2), encoding="utf-8")
    print(f"Comparaison : {args.output_dir}")


if __name__ == "__main__":
    main()
