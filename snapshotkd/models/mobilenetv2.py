"""CIFAR-adapted MobileNetV2 (Sandler et al., 2018).

The ImageNet stem (3x3 stride 2) is replaced by a 3x3 stride-1 convolution, so
that the 32x32 input is downsampled by 16x rather than 32x.  The inverted
residual configuration otherwise follows the standard 1.0x width multiplier.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels
        hidden = in_channels * expand_ratio
        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_channels, hidden, 1))
        layers.extend(
            [
                ConvBNReLU(hidden, hidden, 3, stride=stride, groups=hidden),
                nn.Conv2d(hidden, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class MobileNetV2CIFAR(nn.Module):
    # (expand_ratio, out_channels, num_blocks, stride)
    SETTINGS = (
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    )

    def __init__(self, num_classes: int = 100, width_mult: float = 1.0, dropout: float = 0.0) -> None:
        super().__init__()
        input_channels = _make_divisible(32 * width_mult, 8)
        last_channels = _make_divisible(1280 * max(1.0, width_mult), 8)
        self.stem = ConvBNReLU(3, input_channels, 3, stride=1)

        blocks: list[nn.Module] = []
        channels = input_channels
        for expand_ratio, out_channels, num_blocks, stride in self.SETTINGS:
            out_channels = _make_divisible(out_channels * width_mult, 8)
            for block_index in range(num_blocks):
                blocks.append(
                    InvertedResidual(
                        channels,
                        out_channels,
                        stride if block_index == 0 else 1,
                        expand_ratio,
                    )
                )
                channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.head = ConvBNReLU(channels, last_channels, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(last_channels, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


def _make_divisible(value: float, divisor: int = 8) -> int:
    new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return int(new_value)


def mobilenetv2_cifar(num_classes: int = 100) -> MobileNetV2CIFAR:
    return MobileNetV2CIFAR(num_classes=num_classes)
