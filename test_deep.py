"""Vérifications du CNN profond et de la reprise sur mini-données."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch.utils.data import TensorDataset, DataLoader
from data import DataInfo, DataLoaders
from model_cond import CondModel
from sample import load_model, sample
import train_deep


class DeepCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_cnn27(self):
        model = CondModel(1, 32, 27, 32, conditioning='affine')
        self.assertFalse(model.unet)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 614049)
        self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()), 56)
        y = model(torch.randn(2, 1, 32, 32), torch.randn(2))
        self.assertEqual(y.shape, (2, 1, 32, 32))
        y.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_resume(self):
        def fake_load(*args, **kwargs):
            gen = torch.Generator().manual_seed(7)
            ds = TensorDataset(torch.randn(8,1,32,32,generator=gen),torch.arange(8)%10)
            return DataLoaders(DataLoader(ds,batch_size=2,shuffle=True,
                generator=torch.Generator().manual_seed(42)), DataLoader(ds,batch_size=4)), DataInfo(1,32,10,.66)
        def run(out, epochs):
            argv=['train_deep.py','--device','cpu','--nb-channels','4','--num-blocks','1',
                  '--batch-size','2','--output-dir',str(out),'--epochs',str(epochs)]
            with patch.object(sys,'argv',argv), patch.object(train_deep,
                    'load_dataset_and_make_dataloaders',side_effect=fake_load):
                train_deep.main()
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/'full',Path(tmp)/'resumed'
            run(a,2); run(b,1); run(b,2)
            ca=torch.load(a/'last.pt',weights_only=True)
            cb=torch.load(b/'last.pt',weights_only=True)
            for k in ca['model_state_dict']:
                torch.testing.assert_close(ca['model_state_dict'][k],cb['model_state_dict'][k],rtol=0,atol=0)
            m,sigma,size,c=load_model(b/'best.pt',torch.device('cpu'))
            images,_,_=sample(m,sigma,size,c,torch.device('cpu'),n_images=2,steps=3)
            self.assertTrue(torch.isfinite(images).all())


if __name__ == '__main__':
    unittest.main()
