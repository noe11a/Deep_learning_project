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
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import evaluate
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
    conditioning = architecture.removeprefix('unet_')
    model_architecture = 'baseline' if conditioning == 'baseline' else 'conditioned'
    argv = [
        'train.py', '--architecture', model_architecture, '--epochs', '2',
        '--batch-size', '2', '--nb-channels', '8', '--num-blocks', '1',
        '--cond-channels', '8', '--device', 'cpu', '--seed', '42',
        '--output-dir', str(root_train),
    ]
    if model_architecture == 'conditioned':
        argv += ['--conditioning', conditioning]
    if architecture.startswith('unet_'):
        argv += ['--unet']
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
    assert config['model_config'].get('unet', False) == architecture.startswith('unet_')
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
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1],
                   env={**os.environ, 'OMP_NUM_THREADS': '1'})
    assert (root_sample / 'generated_images.png').is_file()
    assert (root_sample / 'denoising_steps.png').is_file()
    conf = json.loads((root_sample / 'sampling_config.json').read_text(encoding='utf-8'))
    assert conf['seed'] == 17 and conf['rho'] == 5.0 and conf['sigma_max'] == 10.0
    if architecture == 'unet_baseline':
        model, _, _, _ = evaluate.load_model(checkpoint, 'cpu')
        batch = data[:2]
        with torch.no_grad():
            torch.testing.assert_close(model(batch, torch.zeros(2)), model(batch, torch.ones(2)))

        out = root_train / 'evaluation'
        eval_argv = [
            'evaluate.py', '--checkpoint', str(checkpoint), '--n-images', '2',
            '--steps', '3', '--sigmas', '0.5', '--output-dir', str(out), '--device', 'cpu',
        ]
        with patch.object(sys, 'argv', eval_argv), patch.object(
            evaluate, 'load_dataset', return_value=(dataset, dataset, info),
        ):
            evaluate.main()
        metrics = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
        assert metrics['architecture'] == 'baseline' and metrics['unet'] is True
        assert metrics['conditioning'] is None


class TrainGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_training_and_generation(self):
        variants = (
            'baseline', 'affine', 'additive',
            'unet_baseline', 'unet_affine', 'unet_additive',
        )
        with TemporaryDirectory() as tmp:
            for variant in variants:
                with self.subTest(variant=variant):
                    run_one(variant, Path(tmp))
