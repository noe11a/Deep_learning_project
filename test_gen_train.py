"""Test rapide des interfaces CLI, sans téléchargement FashionMNIST.

Exécute train.main() avec un mini-dataset artificiel puis sample.py sur le
checkpoint obtenu. Ce test vérifie le câblage, pas la qualité générative.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import train
from data import DataInfo, DataLoaders


def run_one(architecture: str, root: Path):
    data = torch.randn(6, 1, 8, 8)
    target = torch.zeros(6, dtype=torch.long)
    dataset = TensorDataset(data, target)
    loader_train = DataLoader(dataset, batch_size=2, shuffle=True)
    loader_valid = DataLoader(dataset, batch_size=2, shuffle=False)
    info = DataInfo(1, 8, 10, data.std())
    root_train = root / architecture
    argv = [
        'train.py', '--architecture', 'baseline' if architecture == 'baseline' else 'conditioned', '--epochs', '2',
        '--batch-size', '2', '--nb-channels', '8', '--num-blocks', '1',
        '--cond-channels', '8', '--device', 'cpu', '--seed', '42',
        '--output-dir', str(root_train),
    ]
    if architecture != 'baseline':
        argv += ['--conditioning', architecture]
    with patch.object(sys, 'argv', argv), patch.object(
        train, 'load_dataset_and_make_dataloaders',
        return_value=(DataLoaders(loader_train, loader_valid), info),
    ):
        train.main()

    assert (root_train / 'epoch_001.pt').is_file()
    checkpoint = root_train / 'epoch_002.pt'
    assert checkpoint.is_file()
    config = json.loads((root_train / 'config.json').read_text(encoding='utf-8'))
    assert config['variant'] == architecture
    assert (root_train / 'best.pt').is_file()
    assert (root_train / 'last.pt').is_file()
    assert (root_train / f'{architecture}.pt').is_file()
    with (root_train / 'loss.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2

    root_sample = root / f'{architecture}_samples'
    cmd = [
        sys.executable, 'sample.py', '--checkpoint', str(checkpoint),
        '--output-dir', str(root_sample), '--n-images', '2',
        '--steps', '3', '--seed', '17', '--rho', '5',
        '--sigma-min', '0.01', '--sigma-max', '10', '--device', 'cpu',
    ]
    subprocess.run(cmd, check=True, cwd=Path(__file__).parent,
                   env={**os.environ, 'OMP_NUM_THREADS': '1'})
    assert (root_sample / 'generated_images.png').is_file()
    assert (root_sample / 'denoising_steps.png').is_file()
    conf = json.loads((root_sample / 'sampling_config.json').read_text(encoding='utf-8'))
    assert conf['seed'] == 17 and conf['rho'] == 5.0 and conf['sigma_max'] == 10.0
    print(f'[integration] {architecture}: OK')


if __name__ == '__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        for arch in ('baseline', 'affine', 'additive'):
            run_one(arch, Path(tmp))
    print('Tests de bout en bout réussis (données artificielles).')
