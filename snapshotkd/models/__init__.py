"""CIFAR-adapted model zoo and registry."""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from .densenet import DenseNetCIFAR, densenet40, densenet100
from .mobilenetv2 import MobileNetV2CIFAR, mobilenetv2_cifar
from .resnet import ResNetCIFAR, resnet20
from .wrn import WideResNet, wrn_32_4

MODEL_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "densenet40": densenet40,
    "densenet100": densenet100,
    "wrn32_4": wrn_32_4,
    "resnet20": resnet20,
    "mobilenetv2": mobilenetv2_cifar,
}

MODEL_LABELS: dict[str, str] = {
    "densenet40": "DenseNet-40 (k=12)",
    "densenet100": "DenseNet-100 (k=24)",
    "wrn32_4": "Wide-ResNet-32-4",
    "resnet20": "CIFAR ResNet-20",
    "mobilenetv2": "CIFAR MobileNetV2",
}


def build_model(name: str, num_classes: int = 100) -> nn.Module:
    if name not in MODEL_BUILDERS:
        raise KeyError(f"unknown architecture {name!r}; available: {sorted(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](num_classes=num_classes)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    parameters = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)


__all__ = [
    "DenseNetCIFAR",
    "WideResNet",
    "ResNetCIFAR",
    "MobileNetV2CIFAR",
    "MODEL_BUILDERS",
    "MODEL_LABELS",
    "build_model",
    "count_parameters",
]
