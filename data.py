from collections import namedtuple
from typing import Optional, Tuple
import torch

from torch.utils.data import default_collate, DataLoader, Dataset, random_split
from torchvision.datasets import CelebA, FashionMNIST
import torchvision.transforms as T


DataInfo = namedtuple(
    'DataInfo', 'image_channels image_size num_classes sigma_data')
DataLoaders = namedtuple('DataLoaders', 'train valid')


def collate_images_only(batch):
    # Fonction nommée pour rester sérialisable avec les workers Windows (CelebA).
    return default_collate(batch)[0], None


def load_dataset_and_make_dataloaders(
    dataset_name: str,
    root_dir: str,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    split_seed: int = 42,
    shuffle_seed: int = 42,
) -> Tuple[DataLoaders, DataInfo]:

    train_dataset, valid_dataset, data_info = load_dataset(
        dataset_name, root_dir, split_seed)
    dl = make_dataloaders(train_dataset, valid_dataset,
                          data_info.num_classes, batch_size, num_workers, pin_memory, shuffle_seed)
    return dl, data_info


def load_dataset(dataset_name='FashionMNIST', root_dir='data', split_seed=42) -> Tuple[Dataset, Dataset, DataInfo]:

    match dataset_name:

        case 'FashionMNIST':
            # chaque image passe successivement par ces 3 transformations
            t = T.Compose([
                T.ToTensor(),  # transforms image into tensor (pixels 0-255 to 0-1)
                T.Pad(2),  # add 2 pixels padding
                T.Normalize(mean=(0.5,), std=(0.5,))  # become [-1;1]
            ])
            train_dataset = FashionMNIST(root_dir, download=True, transform=t)
            train_dataset, valid_dataset = random_split(
                train_dataset, [50000, 10000], generator=torch.Generator().manual_seed(split_seed))
            num_classes = 10

        case 'CelebA':
            # centercrop, 128x128 --> réduire
            t = T.Compose([T.ToTensor(), T.CenterCrop(178), T.Resize(
                128, antialias=True), T.Normalize(mean=(0.5,), std=(0.5,))])
            train_dataset = CelebA(root_dir, download=True, transform=t)
            train_dataset, valid_dataset = random_split(
                train_dataset, [150000, 12770], generator=torch.Generator().manual_seed(split_seed))
            num_classes = None

        case other:
            raise RuntimeError('Unknown dataset: ' + other)

    # Estimation sur les 10 000 premières images train, par petits lots.
    # Même split et même sigma_data pour toutes les architectures.
    subset = torch.utils.data.Subset(train_dataset, range(min(10000, len(train_dataset))))
    count, total, squares = 0, 0.0, 0.0
    for x, _ in DataLoader(subset, batch_size=128):
        count += x.numel()
        total += x.double().sum().item()
        squares += x.double().square().sum().item()
    _, c, h, w = x.size()
    assert h == w
    sigma_data = ((squares - total**2 / count) / (count - 1)) ** 0.5

    return train_dataset, valid_dataset, DataInfo(c, h, num_classes, sigma_data)


def make_dataloaders(
    train_dataset: Dataset,
    valid_dataset: Dataset,
    num_classes: Optional[int],
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    shuffle_seed: int = 42,
) -> DataLoaders:

    collate_fn = default_collate if num_classes is not None else collate_images_only
    kwargs = {'collate_fn': collate_fn, 'num_workers': num_workers,
              'persistent_workers': (num_workers > 0), 'pin_memory': pin_memory}

    return DataLoaders(
        train=DataLoader(train_dataset, batch_size=batch_size,
                         shuffle=True, generator=torch.Generator().manual_seed(shuffle_seed), **kwargs),
        valid=DataLoader(valid_dataset, batch_size=2 * batch_size, **kwargs)
    )
