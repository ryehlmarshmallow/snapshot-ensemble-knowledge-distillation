"""Training and evaluation primitives.

The training loop uses SGD with Nesterov momentum, optional bfloat16
autocast, and a caller-supplied iteration-level learning-rate schedule.
Checkpoints are written atomically and contain everything needed to rebuild
the model, so that evaluations never depend on the training process being
alive.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import accuracy, expected_calibration_error, nll

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def configure_runtime() -> None:
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def maybe_compile(model: nn.Module, enabled: bool) -> nn.Module:
    if enabled and hasattr(torch, "compile"):
        return torch.compile(model)
    return model


def build_optimizer(model: nn.Module, lr: float, momentum: float, weight_decay: float, nesterov: bool) -> torch.optim.Optimizer:
    parameters = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(
        parameters,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=nesterov,
    )


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    schedule: Any,
    start_step: int,
    device: torch.device = DEVICE,
    amp: bool = True,
) -> dict[str, float]:
    """Train for one epoch, stepping the LR every mini-batch.

    Returns the sample-weighted mean loss, accuracy, final LR, and wall time.
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    final_lr = 0.0
    started = time.perf_counter()

    for batch_index, (images, targets) in enumerate(loader):
        step = start_step + batch_index
        final_lr = schedule.lr(step)
        _set_lr(optimizer, final_lr)

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=amp):
            logits = model(images)
            loss = criterion(logits.float(), targets)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            total_loss += float(loss.detach()) * targets.size(0)
            total_correct += int((logits.detach().argmax(dim=1) == targets).sum())
            total_samples += targets.size(0)

    elapsed = time.perf_counter() - started
    return {
        "train_loss": total_loss / max(1, total_samples),
        "train_acc": 100.0 * total_correct / max(1, total_samples),
        "lr": final_lr,
        "epoch_time_s": elapsed,
    }


@torch.inference_mode()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device = DEVICE,
    amp: bool = True,
    max_batches: int | None = None,
    output_dtype: type = np.float16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return ``(logits float16, labels int64)`` on CPU."""
    model.eval()
    logits_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for batch_index, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=amp):
            logits = model(images)
        logits_parts.append(logits.float().cpu().numpy().astype(output_dtype))
        label_parts.append(targets.numpy())
    return np.concatenate(logits_parts, axis=0), np.concatenate(label_parts, axis=0)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device = DEVICE,
    amp: bool = True,
) -> dict[str, float]:
    logits, labels = collect_logits(model, loader, device, amp)
    logits32 = logits.astype(np.float32)
    scores = accuracy(logits32, labels)
    return {
        "loss": nll(logits32, labels),
        "top1": scores["top1"],
        "top5": scores["top5"],
        "ece": expected_calibration_error(logits32, labels),
        "n": int(len(labels)),
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    arch: str,
    epoch: int,
    val_metrics: dict[str, float],
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "arch": arch,
        "epoch": epoch,
        "val_metrics": val_metrics,
        "config": config or {},
    }
    if extra:
        payload.update(extra)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def load_state_dict_into(model: nn.Module, checkpoint: dict[str, Any]) -> nn.Module:
    state = checkpoint["model"]
    if any(key.startswith("_orig_mod.") for key in state):
        state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    model.load_state_dict(state)
    return model


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, default=float) + "\n")


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024**2))


@torch.no_grad()
def recompute_bn_statistics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device = DEVICE,
    batches: int = 30,
) -> None:
    """Reset and re-estimate BatchNorm running statistics after weight averaging."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
    model.train()
    for index, batch in enumerate(loader):
        if index >= batches:
            break
        images = batch[0].to(device, non_blocking=True)
        model(images)
    model.eval()
