"""Tests techniques rapides, sans téléchargement ni entraînement sur FashionMNIST."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from model import Model
from model_cond import CondModel
from edm import edm_coefficients
from loss import edm_loss
from sample import build_sigma_schedule, denoise, load_model, sample
from train import train_epoch, validate
from torch.utils.data import DataLoader, TensorDataset


def check(name, model_cls):
    torch.manual_seed(123)
    config = dict(image_channels=1, nb_channels=8, num_blocks=1, cond_channels=8)
    model = model_cls(**config)
    x = torch.randn(2, 1, 8, 8)
    sigma = torch.tensor([0.2, 1.5])
    c_in, _, _, c_noise = edm_coefficients(sigma, 0.65)
    prediction = model(c_in * x, c_noise)
    assert prediction.shape == x.shape
    loss = edm_loss(model, x, 0.65)
    assert loss.isfinite()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if name != "baseline":
        affine = (model.blocks[0].norm1.proj if name == "additive"
                  else model.blocks[0].norm1.affine)
        assert affine.weight.grad is not None
        assert affine.weight.grad.abs().sum() > 0, "Pas de gradient vers le conditionnement"
    model.eval()
    assert denoise(model, x, sigma, 0.65).shape == x.shape
    with TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "model.pt"
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_config": config,
            "sigma_data": 0.65,
            "image_size": 8,
            "epoch": 1,
        }
        if name != "baseline":
            checkpoint["architecture"] = "conditioned"
            checkpoint["model_config"] = {**config, "conditioning": name}
        torch.save(checkpoint, ckpt)
        restored, s_data, im_size, channels = load_model(ckpt, torch.device("cpu"))
        imgs, snapshots, titles = sample(restored, s_data, im_size, channels,
                                        torch.device("cpu"), n_images=2,
                                        steps=3, seed=42)
        assert imgs.shape == (2, 1, 8, 8)
        assert torch.isfinite(imgs).all()
        assert len(snapshots) == len(titles)
        imgs2, _, _ = sample(restored, s_data, im_size, channels,
                             torch.device("cpu"), n_images=2,
                             steps=3, seed=42)
        assert torch.equal(imgs, imgs2), "Les tirages avec seed identique diffèrent"
    # La boucle d'entraînement doit réellement modifier au moins un poids.
    tiny = DataLoader(TensorDataset(torch.randn(4, 1, 8, 8), torch.zeros(4, dtype=torch.long)), batch_size=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.conv_out.weight.detach().clone()
    training_loss = train_epoch(model, tiny, opt, 0.65, torch.device("cpu"))
    assert torch.isfinite(torch.tensor(training_loss))
    assert not torch.equal(before, model.conv_out.weight.detach()), "Adam n'a modifié aucun poids"
    val1 = validate(model, tiny, 0.65, torch.device("cpu"), seed=202)
    val2 = validate(model, tiny, 0.65, torch.device("cpu"), seed=202)
    assert val1 == val2, "Validation non reproductible malgré une seed identique"


class FunctionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sigma_schedule(self):
        schedule = build_sigma_schedule(50)
        self.assertEqual(len(schedule), 50)
        self.assertGreater(schedule[-1].item(), 0)
        self.assertTrue(bool(torch.all(schedule[:-1] > schedule[1:])))

    def test_training_and_sampling_functions(self):
        variants = (
            ("baseline", Model),
            ("affine", CondModel),
            ("additive", partial(CondModel, conditioning="additive")),
        )
        for name, model_cls in variants:
            with self.subTest(variant=name):
                check(name, model_cls)
