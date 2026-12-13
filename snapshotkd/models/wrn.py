"""Wide Residual Network for CIFAR (Zagoruyko & Komodakis, 2016).

The nominal depth follows the convention used by Huang et al. (2017): a
"32-layer, 4x widened" network.  The number of basic blocks per stage is
``round((depth - 4) / 6)``, which yields 5 blocks (7.37M parameters for
CIFAR-100) and matches the parameter budget reported in the project plan.
"""

from __future__ import annotations

import torch
from torch import nn


class WideBasicBlock(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        stride: int,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, 3, stride=1, padding=1, bias=False)
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

        self.shortcut: nn.Module
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Conv2d(in_planes, out_planes, 1, stride=stride, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.relu1(self.norm1(x)))
        out = self.drop(self.conv2(self.relu2(self.norm2(out))))
        return out + self.shortcut(x)


class WideResNet(nn.Module):
    def __init__(
        self,
        depth: int = 32,
        widen: int = 4,
        num_classes: int = 100,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        blocks_per_stage = max(1, round((depth - 4) / 6))
        widths = [16, 16 * widen, 32 * widen, 64 * widen]

        self.conv1 = nn.Conv2d(3, widths[0], 3, stride=1, padding=1, bias=False)
        stages: list[nn.Module] = []
        in_planes = widths[0]
        for stage_index in range(3):
            out_planes = widths[stage_index + 1]
            stride = 1 if stage_index == 0 else 2
            blocks: list[nn.Module] = []
            for block_index in range(blocks_per_stage):
                blocks.append(
                    WideBasicBlock(
                        in_planes if block_index == 0 else out_planes,
                        out_planes,
                        stride if block_index == 0 else 1,
                        drop_rate,
                    )
                )
            stages.append(nn.Sequential(*blocks))
            in_planes = out_planes
        self.stages = nn.ModuleList(stages)
        self.norm = nn.BatchNorm2d(in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_planes, num_classes)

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
        x = self.conv1(x)
        for stage in self.stages:
            x = stage(x)
        x = self.relu(self.norm(x))
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def wrn_32_4(num_classes: int = 100) -> WideResNet:
    return WideResNet(depth=32, widen=4, num_classes=num_classes)
