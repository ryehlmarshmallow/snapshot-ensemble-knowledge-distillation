"""Configuration objects shared by the training and analysis entry points.

Every run is described by a :class:`RunConfig`.  The configuration is written
verbatim to ``results/runs/<run_id>/config.json`` so that each reported number
can be traced back to the exact hyperparameters that produced it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Mode = Literal["single", "nocycle", "singlecycle", "snapshot", "swa"]


@dataclass
class TrainConfig:
    """Hyperparameters of one supervised training run."""

    run_id: str
    arch: str
    mode: Mode = "single"
    epochs: int = 300
    cycles: int = 1
    lr: float = 0.1
    lr_min: float = 0.0
    weight_decay: float = 1e-4
    momentum: float = 0.9
    nesterov: bool = True
    batch_size: int = 64
    seed: int = 0
    val_fraction: float = 0.1
    num_workers: int = 6
    amp: bool = True
    compile: bool = True
    channels_last: bool = False
    grad_checkpoint: bool = False
    # Optional stratified subsampling of the training split (fraction in (0, 1]).
    train_fraction: float = 1.0
    # Save a checkpoint at the end of every cycle (snapshot modes) or at these
    # epoch indices (nocycle mode).
    snapshot_epochs: list[int] = field(default_factory=list)
    swa_start: int = 0
    eval_test_every_epoch: bool = False
    eval_every: int = 1
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")


@dataclass
class KDConfig:
    """Hyperparameters of one knowledge-distillation run."""

    run_id: str
    student_arch: str
    teacher_run_ids: list[str]
    teacher_labels: list[str]
    regime: Literal["scratch", "single_kd", "ensemble_kd"] = "scratch"
    epochs: int = 200
    batch_size: int = 64
    lr: float = 0.1
    weight_decay: float = 1e-4
    momentum: float = 0.9
    nesterov: bool = True
    temperature: float = 4.0
    gamma: float = 0.9
    aggregation: Literal[
        "prob", "logit", "val_weighted", "inv_entropy", "logit_std_prob"
    ] = "prob"
    dkd_alpha: float = 0.0
    dkd_beta: float = 0.0
    tau: float = 1.0
    seed: int = 0
    val_fraction: float = 0.1
    num_workers: int = 6
    amp: bool = True
    compile: bool = True
    train_fraction: float = 1.0
    teacher_selection: Literal["single", "snapshots"] = "single"
    teacher_cache_path: str = ""
    swa_start: int = 0
    eval_every: int = 1
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")
