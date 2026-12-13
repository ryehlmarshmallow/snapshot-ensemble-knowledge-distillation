"""CIFAR-100 data pipeline.

The training protocol follows Huang et al. (2017): 4-pixel zero padding,
random 32x32 crop, random horizontal flip, and channel normalization.  The
50,000-image training set is split once into a stratified 45,000/5,000
train/validation partition; the 10,000-image test set is touched only for
final reporting and diagnostic analysis.

All transforms are plain ``torchvision.transforms.v2`` objects, which are
picklable and therefore compatible with the ``forkserver`` start method used
by Python 3.14 on Linux.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
DATA_ROOT = Path("data")
META_DIR = Path("results/metadata")


def build_transform(train: bool) -> transforms.Compose:
    """Return the standard CIFAR-100 train or test transform."""
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4, padding_mode="constant"),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def _fine_to_coarse_mapping(root: Path = DATA_ROOT) -> dict[int, int]:
    """Derive the fine-to-coarse label map from the CIFAR-100 pickle."""
    with (root / "cifar-100-python" / "train").open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    mapping: dict[int, int] = {}
    for fine, coarse in zip(payload["fine_labels"], payload["coarse_labels"]):
        mapping[int(fine)] = int(coarse)
    return dict(sorted(mapping.items()))


def fine_to_coarse_tensor(root: Path = DATA_ROOT) -> torch.Tensor:
    mapping = _fine_to_coarse_mapping(root)
    return torch.tensor([mapping[i] for i in range(100)], dtype=torch.long)


def save_metadata(root: Path = DATA_ROOT) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    mapping = _fine_to_coarse_mapping(root)
    meta_path = META_DIR / "cifar100_fine_to_coarse.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps(mapping, indent=2) + "\n")

    with (root / "cifar-100-python" / "meta").open("rb") as handle:
        meta = pickle.load(handle, encoding="latin1")
    names_path = META_DIR / "cifar100_class_names.json"
    if not names_path.exists():
        names_path.write_text(
            json.dumps(
                {
                    "fine": meta["fine_label_names"],
                    "coarse": meta["coarse_label_names"],
                },
                indent=2,
            )
            + "\n"
        )


def stratified_indices(
    targets: np.ndarray | torch.Tensor,
    fraction: float,
    seed: int,
    num_classes: int = 100,
) -> np.ndarray:
    """Select a class-balanced subset of ``fraction`` of the data."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for cls in range(num_classes):
        idx = np.flatnonzero(targets == cls)
        rng.shuffle(idx)
        take = max(1, int(round(len(idx) * fraction)))
        selected.append(idx[:take])
    return np.sort(np.concatenate(selected))


def train_val_split(
    targets: np.ndarray | torch.Tensor,
    val_fraction: float = 0.1,
    seed: int = 0,
    num_classes: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stratified ``(train_idx, val_idx)`` arrays of the 50k train set."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for cls in range(num_classes):
        idx = np.flatnonzero(targets == cls)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    return np.sort(np.concatenate(train_parts)), np.sort(np.concatenate(val_parts))


class IndexedCIFAR100(Dataset):
    """CIFAR-100 subset with a fixed transform and optional index return."""

    def __init__(
        self,
        root: str | Path,
        train: bool,
        indices: np.ndarray | None = None,
        transform: transforms.Compose | None = None,
        return_index: bool = False,
    ) -> None:
        self.base = CIFAR100(root=str(root), train=train, download=True, transform=None)
        self.indices = np.arange(len(self.base)) if indices is None else np.asarray(indices)
        self.transform = transform
        self.return_index = return_index
        self.targets = np.asarray(self.base.targets)[self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        image, target = self.base[index]
        if self.transform is not None:
            image = self.transform(image)
        if self.return_index:
            return image, target, index
        return image, target


def _loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    drop_last: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        generator=generator,
    )


def make_loaders(
    batch_size: int = 64,
    val_fraction: float = 0.1,
    seed: int = 0,
    num_workers: int = 6,
    train_fraction: float = 1.0,
    root: str | Path = DATA_ROOT,
    save_splits: bool = True,
    return_index: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, np.ndarray]]:
    """Build train/validation/test loaders and persist the split indices.

    ``train_fraction`` further subsamples the 45k training partition in a
    class-balanced way (used by the low-data regularization experiment).
    """
    save_metadata(Path(root))
    probe = CIFAR100(root=str(root), train=True, download=True)
    targets = np.asarray(probe.targets)
    train_idx, val_idx = train_val_split(targets, val_fraction, seed)
    if train_fraction < 1.0:
        local = stratified_indices(targets[train_idx], train_fraction, seed + 1)
        train_idx = train_idx[local]

    train_set = IndexedCIFAR100(root, True, train_idx, build_transform(True), return_index=return_index)
    val_set = IndexedCIFAR100(root, True, val_idx, build_transform(False))
    test_set = IndexedCIFAR100(root, False, None, build_transform(False))

    splits = {"train": train_idx, "val": val_idx}
    if save_splits:
        split_dir = Path("results/splits")
        split_dir.mkdir(parents=True, exist_ok=True)
        tag = f"seed{seed}_val{val_fraction:g}_trainfrac{train_fraction:g}"
        np.savez(split_dir / f"{tag}.npz", **splits)

    train_loader = _loader(train_set, batch_size, True, num_workers, seed, True)
    val_loader = _loader(val_set, batch_size, False, num_workers, seed, False)
    test_loader = _loader(test_set, batch_size, False, num_workers, seed, False)
    return train_loader, val_loader, test_loader, splits


def iter_batches(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    return iter(loader)


def make_clean_train_loader(
    batch_size: int = 128,
    val_fraction: float = 0.1,
    seed: int = 0,
    num_workers: int = 6,
    train_fraction: float = 1.0,
    root: str | Path = DATA_ROOT,
) -> tuple[DataLoader, np.ndarray]:
    """Deterministic, non-augmented pass over the training split.

    Used to precompute teacher logits once when on-the-fly forward passes of a
    large snapshot ensemble would dominate the training budget.
    """
    save_metadata(Path(root))
    probe = CIFAR100(root=str(root), train=True, download=True)
    targets = np.asarray(probe.targets)
    train_idx, _ = train_val_split(targets, val_fraction, seed)
    if train_fraction < 1.0:
        local = stratified_indices(targets[train_idx], train_fraction, seed + 1)
        train_idx = train_idx[local]
    dataset = IndexedCIFAR100(root, True, train_idx, build_transform(False), return_index=True)
    loader = _loader(dataset, batch_size, False, num_workers, seed, False)
    return loader, train_idx
