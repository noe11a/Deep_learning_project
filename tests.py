"""Vérifications rapides sur tenseurs artificiels, sans télécharger FashionMNIST."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from loss import edm_loss
from model import Model
from model_cond import CondModel
from sample import build_sigma_schedule, load_model, sample
from train import train_epoch, validate


class EDMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_modeles(self):
        variantes = (
            ("baseline", None, False, 1),
            ("conditioned", "additive", False, 1),
            ("conditioned", "affine", False, 1),
            ("baseline", None, True, 1),
            ("conditioned", "additive", True, 1),
            ("conditioned", "affine", True, 1),
            ("conditioned", "affine", False, 27),
        )
        for architecture, conditioning, unet, blocs in variantes:
            with self.subTest(conditioning=conditioning, unet=unet, blocs=blocs):
                torch.manual_seed(123)
                config = dict(image_channels=1, nb_channels=4,
                              num_blocks=blocs, cond_channels=8)
                if architecture == "conditioned" or unet:
                    config.update(conditioning=conditioning, unet=unet)
                    model = CondModel(**config)
                else:
                    model = Model(**config)
                images = torch.randn(2, 1, 8, 8)
                bruit = torch.tensor([0.2, 1.5])
                self.assertEqual(model(images, bruit).shape, images.shape)

                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                optimizer.zero_grad()
                loss = edm_loss(model, images, 0.65)
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                if conditioning is not None:
                    norm = model.blocks[0].norm1
                    projection = norm.proj if conditioning == "additive" else norm.affine
                    self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
                before = model.conv_out.weight.detach().clone()
                optimizer.step()
                self.assertFalse(torch.equal(before, model.conv_out.weight))

                model.eval()
                with torch.no_grad():
                    expected = model(images, bruit)
                    if conditioning is None:
                        torch.testing.assert_close(expected, model(images, bruit + 1))
                with TemporaryDirectory() as directory:
                    checkpoint = Path(directory) / "model.pt"
                    torch.save(dict(architecture=architecture, model_config=config,
                                    model_state_dict=model.state_dict(), sigma_data=0.65,
                                    image_size=8), checkpoint)
                    restored, sigma, size, channels = load_model(checkpoint, torch.device("cpu"))
                    with torch.no_grad():
                        torch.testing.assert_close(expected, restored(images, bruit), rtol=0, atol=0)
                    generated, snapshots, titles = sample(
                        restored, sigma, size, channels, torch.device("cpu"),
                        n_images=2, steps=3, seed=42)
                    self.assertEqual(generated.shape, images.shape)
                    self.assertTrue(torch.isfinite(generated).all().item())
                    self.assertEqual(len(snapshots), len(titles))
                    repeated, _, _ = sample(restored, sigma, size, channels,
                                            torch.device("cpu"), n_images=2, steps=3, seed=42)
                    self.assertTrue(torch.equal(generated, repeated))

    def test_boucles_entrainement_validation(self):
        torch.manual_seed(42)
        model = Model(1, 4, 1, 8)
        loader = DataLoader(TensorDataset(torch.randn(4, 1, 8, 8), torch.zeros(4)), batch_size=2)
        before = model.conv_out.weight.detach().clone()
        loss = train_epoch(model, loader, torch.optim.Adam(model.parameters()), 0.65, torch.device("cpu"))
        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertFalse(torch.equal(before, model.conv_out.weight))
        rng = torch.get_rng_state().clone()
        first = validate(model, loader, 0.65, torch.device("cpu"), seed=202)
        second = validate(model, loader, 0.65, torch.device("cpu"), seed=202)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_cnn_profond_historique(self):
        model = CondModel(1, 32, 27, 32, conditioning="affine")
        self.assertEqual(len(model.blocks), 27)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 614049)
        self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()), 56)
        with torch.no_grad():
            self.assertEqual(model(torch.randn(2, 1, 8, 8), torch.zeros(2)).shape, (2, 1, 8, 8))

    def test_echelle_bruit(self):
        sigmas = build_sigma_schedule(50)
        self.assertEqual(len(sigmas), 50)
        self.assertGreater(sigmas[-1].item(), 0)
        self.assertTrue(torch.all(sigmas[:-1] > sigmas[1:]).item())


if __name__ == "__main__":
    unittest.main(verbosity=2)
