"""CIFAR-adapted DenseNet (Huang et al., 2017).

The stem is a single 3x3 convolution with stride 1 and no max-pooling, as used
for 32x32 inputs.  Dense blocks use pre-activation BN-ReLU-Conv(3x3) layers;
transition layers use BN-ReLU-Conv(1x1) followed by 2x2 average pooling with
no channel compression (theta = 1.0), matching the non-bottleneck CIFAR
configuration of Huang et al.
"""

from __future__ import annotations

import torch
import torch.utils.checkpoint as cp
from torch import nn


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, growth_rate, 3, padding=1, bias=False)
        self.drop = nn.Dropout2d(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(self.drop(self.relu(self.norm(x))))
        return torch.cat([x, out], dim=1)


class Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.pool = nn.AvgPool2d(2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(self.relu(self.norm(x))))


class DenseBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_layers: int,
        growth_rate: int,
        drop_rate: float,
        checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.checkpoint = checkpoint
        layers: list[nn.Module] = []
        channels = in_channels
        for _ in range(num_layers):
            layers.append(DenseLayer(channels, growth_rate, drop_rate))
            channels += growth_rate
        self.layers = nn.Sequential(*layers)
        self.out_channels = channels

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class DenseNetCIFAR(nn.Module):
    """DenseNet for 32x32 inputs with optional bottleneck layers."""

    def __init__(
        self,
        depth: int = 40,
        growth_rate: int = 12,
        num_classes: int = 100,
        compression: float = 1.0,
        bottleneck: bool = False,
        drop_rate: float = 0.0,
        init_channels: int | None = None,
        checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if (depth - 4) % 3 != 0:
            raise ValueError(f"depth must satisfy (depth-4) % 3 == 0, got {depth}")
        num_layers = (depth - 4) // 3
        self.num_layers = num_layers
        stem_channels = init_channels or 2 * growth_rate
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        channels = stem_channels
        blocks: list[nn.Module] = []
        transitions: list[nn.Module] = []
        for block_index in range(3):
            blocks.append(DenseBlock(channels, num_layers, growth_rate, drop_rate, checkpoint))
            channels = blocks[-1].out_channels
            if block_index < 2:
                out_channels = int(channels * compression)
                transitions.append(Transition(channels, out_channels))
                channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.transitions = nn.ModuleList(transitions)
        self.final_norm = nn.BatchNorm2d(channels)
        self.final_relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index < len(self.transitions):
                x = self.transitions[index](x)
        x = self.final_relu(self.final_norm(x))
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def densenet40(num_classes: int = 100) -> DenseNetCIFAR:
    return DenseNetCIFAR(depth=40, growth_rate=12, num_classes=num_classes, compression=1.0)


def densenet100(num_classes: int = 100) -> DenseNetCIFAR:
    return DenseNetCIFAR(
        depth=100, growth_rate=24, num_classes=num_classes, compression=1.0, checkpoint=False
    )
