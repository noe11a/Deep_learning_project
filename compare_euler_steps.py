"""Compare le FID et la durée de génération pour plusieurs nombres de pas d’Euler."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.utils import make_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent,
                        help="Dossier contenant les scripts du projet.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 20, 50, 70, 100, 120],
                        help="Nombres de pas à comparer (par défaut 10, 20, 50, 70, 100, 120).")
    args = parser.parse_args()

    if any(steps < 2 for steps in args.steps) or len(set(args.steps)) != len(args.steps):
        parser.error("Les nombres de pas doivent être distincts et supérieurs ou égaux à 2.")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA est indisponible.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS est indisponible.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    # Inception accumule les statistiques du FID en float64, indisponible sur MPS.
    fid_device = torch.device("cpu") if device.type == "mps" else device

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choisir un dossier de sortie vide.")

    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as error:
        parser.error(f"Installez les dépendances de requirements.txt pour le FID : {error}")

    sys.path.insert(0, str(args.project.resolve()))
    from data import load_dataset
    from evaluate import fid_input
    from sample import load_model, sample

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    if config.get("conditioning") != "affine" or config.get("nb_channels") != 64:
        parser.error("Le checkpoint doit être un modèle affine à 64 canaux.")
    model, sigma_data, size, channels = load_model(args.checkpoint, device)

    count, batch_size, seed = 1000, 64, 1234
    split_seed = checkpoint["config"]["split_seed"]
    _, validation, _ = load_dataset("FashionMNIST", args.data_dir, split_seed=split_seed)
    real_batches = DataLoader(Subset(validation, range(count)), batch_size=batch_size)
    torch.hub.set_dir(str((args.data_dir / "torch_hub").resolve()))
    metric = FrechetInceptionDistance(
        feature=2048, normalize=False, reset_real_features=False
    ).to(fid_device).set_dtype(torch.float64)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_validation_loss": checkpoint.get("valid_loss"),
        "model_config": config,
        "dataset": "FashionMNIST",
        "split_seed": split_seed,
        "n_images": count,
        "batch_size": batch_size,
        "seed": seed,
        "steps": args.steps,
        "rho": 7,
        "sigma_min": 0.002,
        "sigma_max": 80,
        "fid_features": 2048,
        "fid_preprocessing": "padded32_uint8_rgb",
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "fid_device": str(fid_device),
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("Calcul des caractéristiques des 1 000 images de validation.", flush=True)
    with torch.inference_mode():
        for images, _ in real_batches:
            metric.update(fid_input(images.to(fid_device)), real=True)

        # Un lot d'échauffement exclu du chronométrage.
        sample(model, sigma_data, size, channels, device, n_images=batch_size, steps=10, seed=seed)

        with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as output:
            fields = ("steps", "fid", "generation_seconds", "images_per_second", "examples")
            table = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            table.writeheader()
            for steps in args.steps:
                metric.reset()
                seconds = 0.0
                for offset in range(0, count, batch_size):
                    batch_count = min(batch_size, count - offset)
                    synchronize()
                    start = perf_counter()
                    generated, _, _ = sample(
                        model, sigma_data, size, channels, device,
                        n_images=batch_count, steps=steps, seed=seed + offset,
                    )
                    synchronize()
                    seconds += perf_counter() - start
                    if offset == 0:
                        examples = generated[:16].clone()
                    metric.update(fid_input(generated.to(fid_device)), real=False)
                    print(f"{steps} pas : {offset + batch_count}/{count}", flush=True)

                fid = float(metric.compute())
                if not math.isfinite(fid):
                    raise RuntimeError(f"FID non fini à {steps} pas.")
                name = f"samples_{steps:03}_steps.png"
                pixels = ((examples.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
                grid = make_grid(pixels, nrow=8)
                Image.fromarray(grid.permute(1, 2, 0).numpy()).save(args.output_dir / name)
                table.writerow(dict(
                    steps=steps, fid=fid, generation_seconds=seconds,
                    images_per_second=count / seconds, examples=name,
                ))
                output.flush()


if __name__ == "__main__":
    main()
