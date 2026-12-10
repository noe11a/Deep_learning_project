"""Entraînement du CNN résiduel profond avec reprise à la dernière époque complète."""
import argparse
import csv
import json
import hashlib
import os
import time
from pathlib import Path
import torch
from data import load_dataset_and_make_dataloaders
from model_cond import CondModel
from train import train_epoch, validate


def atomic_save(value, path):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=.001)
    p.add_argument('--nb-channels', type=int, default=32)
    p.add_argument('--num-blocks', type=int, default=27)
    p.add_argument('--conditioning', choices=['affine', 'additive', 'none'], default='affine')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or not 0 < args.learning_rate < float('inf'):
        p.error('epochs >= 1, batch >= 2 et learning-rate fini positif requis')
    device = torch.device(args.device)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('GPU absent : activer un GPU Colab.')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    loaders, info = load_dataset_and_make_dataloaders('FashionMNIST', args.data_dir,
        args.batch_size, split_seed=args.split_seed, shuffle_seed=args.seed,
        pin_memory=device.type == 'cuda')
    conditioning = None if args.conditioning == 'none' else args.conditioning
    model_config = dict(image_channels=1, nb_channels=args.nb_channels,
        num_blocks=args.num_blocks, cond_channels=32, conditioning=conditioning)
    torch.manual_seed(args.seed + 100)
    model = CondModel(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    config = dict(architecture='conditioned',
        variant=f'cnn_B{args.num_blocks}_'+args.conditioning,
        model_config=model_config, sigma_data=float(info.sigma_data), image_size=32,
        num_parameters=sum(v.numel() for v in model.parameters()),
        epochs=args.epochs, seed=args.seed, split_seed=args.split_seed,
        batch_size=args.batch_size, learning_rate=args.learning_rate, zero_init=False,
        validation_seed=1234, optimizer='Adam', torch_version=str(torch.__version__),
        device=str(device), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None,
        source_commit='0d3b1faf9ce0bf788da67df6839f73c603cd959e',
        training_code_sha256=hashlib.sha256(b''.join(Path(f).read_bytes() for f in
            ['train_deep.py','model_cond.py','model.py','train.py','loss.py','edm.py','data.py'])).hexdigest())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    start_epoch, best, best_epoch, elapsed, rows = 1, float('inf'), 0, 0., []
    if (out/'last.pt').exists():
        ck = torch.load(out/'last.pt', map_location=device, weights_only=True)
        if ck['epoch'] > args.epochs:
            raise ValueError('Ce modèle dépasse déjà le budget demandé. Reprendre la phase finale ou choisir un nouveau dossier.')
        # Le changement de budget d'époques est autorisé, les autres paramètres restent fixes.
        for key in ['architecture', 'model_config', 'seed', 'split_seed', 'batch_size',
                    'learning_rate', 'sigma_data', 'validation_seed', 'source_commit', 'training_code_sha256', 'torch_version', 'device']:
            if ck['config'][key] != config[key]:
                raise ValueError(f'Reprise incompatible : {key}')
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        torch.set_rng_state(ck['rng_cpu'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([s.cpu() for s in ck['rng_cuda']])
        loaders.train.generator.set_state(ck['rng_loader'].cpu())
        start_epoch = ck['epoch'] + 1
        best, best_epoch, elapsed, rows = ck['best_loss'], ck['best_epoch'], ck['elapsed'], ck['rows']
        # Réparer best.pt si une coupure a suivi l'écriture de last.pt.
        if ck['epoch'] == best_epoch:
            atomic_save(ck, out/'best.pt')
    else:
        if any(out.iterdir()):
            raise ValueError('Dossier non vide sans last.pt : choisir un nouveau dossier.')
        torch.manual_seed(args.seed + 1000)
    (out/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        tick = time.perf_counter()
        tr = train_epoch(model, loaders.train, optimizer, info.sigma_data, device)
        va = validate(model, loaders.valid, info.sigma_data, device, seed=1234)
        if not torch.isfinite(torch.tensor(va)):
            raise RuntimeError('Validation non finie')
        rows.append(dict(epoch=epoch, train_loss=tr, valid_loss=va, epoch_seconds=time.perf_counter()-tick))
        if va < best:
            best, best_epoch = va, epoch
        ck = dict(architecture=config['architecture'], model_config=model_config,
            model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
            sigma_data=float(info.sigma_data), image_size=32, epoch=epoch, seed=args.seed,
            config=config, valid_loss=va, best_loss=best, best_epoch=best_epoch,
            elapsed=elapsed+time.perf_counter()-start, rows=rows,
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            rng_loader=loaders.train.generator.get_state())
        atomic_save(ck, out/'last.pt')
        if epoch == best_epoch:
            atomic_save(ck, out/'best.pt')
        print(f'{out.name}: {epoch}/{args.epochs} train={tr:.6f} valid={va:.6f}', flush=True)
        write_metrics(out, rows, best, best_epoch, ck['elapsed'], config)
    # Réparer aussi les métriques si l'exécution précédente a fini après last.pt.
    if rows:
        write_metrics(out, rows, best, best_epoch, elapsed+time.perf_counter()-start, config)


def write_metrics(out, rows, best, best_epoch, elapsed, config):
    with (out/'loss.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out/'metrics.json').write_text(json.dumps(dict(best_epoch=best_epoch, best_valid_loss=best,
        last_train_loss=rows[-1]['train_loss'], last_valid_loss=rows[-1]['valid_loss'],
        training_seconds=elapsed, num_parameters=config['num_parameters']), indent=2))


if __name__ == '__main__':
    main()
