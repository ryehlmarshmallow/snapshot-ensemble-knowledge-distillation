"""Supervised training drivers for the Snapshot Ensemble reproduction.

Modes
-----
``single``       Standard step-decay schedule, one final model.
``nocycle``      Standard step-decay schedule with snapshots at fixed epochs.
``snapshot``     Cyclic cosine annealing (Eq. 2) with one snapshot per cycle.
``singlecycle``  A freshly initialized model for every cosine cycle.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import TrainConfig
from .data import make_loaders
from .engine import (
    DEVICE,
    append_jsonl,
    build_optimizer,
    collect_logits,
    configure_runtime,
    evaluate,
    load_checkpoint,
    load_state_dict_into,
    maybe_compile,
    peak_vram_mb,
    recompute_bn_statistics,
    save_checkpoint,
    set_seed,
    train_one_epoch,
    write_json,
)
from .metrics import (
    accuracy,
    ensemble_logits,
    error_rate,
    expected_calibration_error,
    nll,
    softmax,
)
from .models import MODEL_LABELS, build_model, count_parameters
from .models.densenet import DenseBlock
from .schedules import CyclicCosine, StepDecay, cycle_epoch_bounds


def _prepare_run(cfg: TrainConfig, overwrite: bool) -> tuple[Path, Path]:
    run_dir = Path("results/runs") / cfg.run_id
    checkpoint_dir = Path("checkpoints") / cfg.run_id
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run {cfg.run_id} already exists; pass --overwrite to replace it")
        shutil.rmtree(run_dir)
    if checkpoint_dir.exists():
        if not overwrite:
            raise FileExistsError(f"checkpoint directory for {cfg.run_id} already exists")
        shutil.rmtree(checkpoint_dir)
    run_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    cfg.save(run_dir / "config.json")
    return run_dir, checkpoint_dir


def _snapshot_schedule(cfg: TrainConfig) -> list[int]:
    if cfg.mode in ("single", "swa"):
        return []
    if cfg.mode == "singlecycle":
        return cycle_epoch_bounds(cfg.epochs, cfg.cycles)[1:]
    if cfg.snapshot_epochs:
        return sorted(set(cfg.snapshot_epochs))
    bounds = cycle_epoch_bounds(cfg.epochs, cfg.cycles)
    return bounds[1:]


def _checkpoint_name(index: int, mode: str) -> str:
    return f"snapshot_{index:02d}.pt" if mode != "single" else "final.pt"


def _evaluate_checkpoints(
    cfg: TrainConfig,
    checkpoint_paths: list[Path],
    val_loader,
    test_loader,
    run_dir: Path,
) -> dict[str, Any]:
    """Evaluate every checkpoint, cache logits, and summarize ensembles."""
    model = build_model(cfg.arch).to(DEVICE)
    if cfg.grad_checkpoint:
        for module in model.modules():
            if isinstance(module, DenseBlock):
                module.checkpoint = True
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    keys: list[str] = []
    val_logits: list[np.ndarray] = []
    test_logits: list[np.ndarray] = []
    individual: dict[str, dict[str, float]] = {}
    labels_val: np.ndarray | None = None
    labels_test: np.ndarray | None = None

    for path in checkpoint_paths:
        checkpoint = load_checkpoint(path)
        load_state_dict_into(model, checkpoint)
        model.eval()
        v_logits, v_labels = collect_logits(model, val_loader, DEVICE, cfg.amp)
        t_logits, t_labels = collect_logits(model, test_loader, DEVICE, cfg.amp)
        if labels_val is None:
            labels_val, labels_test = v_labels, t_labels
        key = path.stem
        keys.append(key)
        val_logits.append(v_logits)
        test_logits.append(t_logits)

        t32 = t_logits.astype(np.float32)
        v32 = v_logits.astype(np.float32)
        scores = accuracy(t32, t_labels)
        individual[key] = {
            "val_top1": float(accuracy(v32, v_labels)["top1"]),
            "test_top1": float(scores["top1"]),
            "test_top5": float(scores["top5"]),
            "test_error": error_rate(t32, t_labels),
            "test_nll": nll(t32, t_labels),
            "test_ece": expected_calibration_error(t32, t_labels),
            "epoch": int(checkpoint.get("epoch", -1)),
        }

    np.savez_compressed(
        eval_dir / "val_logits.npz",
        labels=labels_val,
        **{key: value for key, value in zip(keys, val_logits)},
    )
    np.savez_compressed(
        eval_dir / "test_logits.npz",
        labels=labels_test,
        **{key: value for key, value in zip(keys, test_logits)},
    )

    def _curve(selection: str) -> list[dict[str, float]]:
        curve: list[dict[str, float]] = []
        for size in range(1, len(keys) + 1):
            chosen = keys[:size] if selection == "cumulative" else keys[-size:]
            member_logits = [test_logits[keys.index(key)] for key in chosen]
            averaged = ensemble_logits(member_logits, mode="prob")
            averaged32 = averaged.astype(np.float32)
            scores = accuracy(averaged32, labels_test)
            curve.append(
                {
                    "m": size,
                    "test_top1": float(scores["top1"]),
                    "test_top5": float(scores["top5"]),
                    "test_error": error_rate(averaged32, labels_test),
                    "test_nll": nll(averaged32, labels_test),
                    "test_ece": expected_calibration_error(averaged32, labels_test),
                }
            )
        return curve

    cumulative = _curve("cumulative")
    last_m = _curve("last")
    summary = {
        "run_id": cfg.run_id,
        "arch": cfg.arch,
        "mode": cfg.mode,
        "params": count_parameters(build_model(cfg.arch)),
        "checkpoints": keys,
        "individual": individual,
        "cumulative_m": cumulative,
        "last_m": last_m,
    }
    write_json(eval_dir / "metrics.json", summary)
    return summary


def _run_singlecycle(
    cfg: TrainConfig,
    train_loader,
    val_loader,
    test_loader,
    run_dir: Path,
    checkpoint_dir: Path,
    metrics_path: Path,
) -> list[Path]:
    bounds = cycle_epoch_bounds(cfg.epochs, cfg.cycles)
    steps_per_epoch = len(train_loader)
    criterion = nn.CrossEntropyLoss()
    checkpoint_paths: list[Path] = []
    global_epoch = 0
    for cycle in range(cfg.cycles):
        cycle_epochs = bounds[cycle + 1] - bounds[cycle]
        model = build_model(cfg.arch).to(DEVICE)
        if cfg.grad_checkpoint:
            for module in model.modules():
                if isinstance(module, DenseBlock):
                    module.checkpoint = True
        compiled = maybe_compile(model, cfg.compile)
        optimizer = build_optimizer(model, cfg.lr, cfg.momentum, cfg.weight_decay, cfg.nesterov)
        schedule = CyclicCosine(cycle_epochs, 1, cfg.lr, steps_per_epoch)
        for local_epoch in range(cycle_epochs):
            metrics = train_one_epoch(
                compiled,
                train_loader,
                optimizer,
                criterion,
                schedule,
                local_epoch * steps_per_epoch,
                DEVICE,
                cfg.amp,
            )
            global_epoch += 1
            do_eval = (local_epoch + 1 == cycle_epochs) or (global_epoch % cfg.eval_every == 0)
            val = evaluate(compiled, val_loader, DEVICE, cfg.amp) if do_eval else None
            payload = {"epoch": global_epoch, "cycle": cycle + 1, **metrics}
            if val is not None:
                payload.update({"val_loss": val["loss"], "val_top1": val["top1"], "val_top5": val["top5"]})
            append_jsonl(metrics_path, payload)
        path = checkpoint_dir / _checkpoint_name(cycle + 1, cfg.mode)
        save_checkpoint(path, model, cfg.arch, global_epoch, {"top1": val["top1"]}, cfg.to_dict(), {"cycle": cycle + 1})
        checkpoint_paths.append(path)
    return checkpoint_paths


def run_supervised(cfg: TrainConfig, overwrite: bool = False) -> dict[str, Any]:
    """Train, checkpoint, evaluate, and persist one supervised run."""
    configure_runtime()
    set_seed(cfg.seed)
    run_dir, checkpoint_dir = _prepare_run(cfg, overwrite)
    metrics_path = run_dir / "metrics.jsonl"

    train_loader, val_loader, test_loader, _ = make_loaders(
        batch_size=cfg.batch_size,
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        train_fraction=cfg.train_fraction,
    )
    steps_per_epoch = len(train_loader)
    snapshot_epochs = _snapshot_schedule(cfg)
    criterion = nn.CrossEntropyLoss()
    checkpoint_paths: list[Path] = []
    started = time.perf_counter()

    if cfg.mode == "singlecycle":
        checkpoint_paths = _run_singlecycle(
            cfg, train_loader, val_loader, test_loader, run_dir, checkpoint_dir, metrics_path
        )
        model = None
    else:
        model = build_model(cfg.arch).to(DEVICE)
        if cfg.grad_checkpoint:
            for module in model.modules():
                if isinstance(module, DenseBlock):
                    module.checkpoint = True
        compiled = maybe_compile(model, cfg.compile)
        optimizer = build_optimizer(model, cfg.lr, cfg.momentum, cfg.weight_decay, cfg.nesterov)
        if cfg.mode in ("snapshot", "swa"):
            schedule = CyclicCosine(cfg.epochs, cfg.cycles, cfg.lr, steps_per_epoch)
        else:
            schedule = StepDecay(cfg.epochs * steps_per_epoch, cfg.lr)

        swa_sum: dict[str, torch.Tensor] | None = None
        swa_count = 0
        for epoch in range(1, cfg.epochs + 1):
            metrics = train_one_epoch(
                compiled,
                train_loader,
                optimizer,
                criterion,
                schedule,
                (epoch - 1) * steps_per_epoch,
                DEVICE,
                cfg.amp,
            )
            do_eval = (
                epoch % cfg.eval_every == 0
                or epoch == cfg.epochs
                or epoch in snapshot_epochs
            )
            val = evaluate(compiled, val_loader, DEVICE, cfg.amp) if do_eval else None
            payload = {"epoch": epoch, **metrics}
            if val is not None:
                payload.update({"val_loss": val["loss"], "val_top1": val["top1"], "val_top5": val["top5"]})
            append_jsonl(metrics_path, payload)
            if epoch % 10 == 0 or epoch == cfg.epochs:
                val_text = f"val_top1={val['top1']:.2f}" if val is not None else "val_top1=-"
                print(
                    f"[{cfg.run_id}] epoch {epoch:3d}/{cfg.epochs} "
                    f"train_loss={metrics['train_loss']:.4f} {val_text} "
                    f"lr={metrics['lr']:.5f} ({metrics['epoch_time_s']:.1f}s)",
                    flush=True,
                )
            if cfg.mode == "swa" and cfg.swa_start > 0 and epoch >= cfg.swa_start:
                state = model.state_dict()
                if swa_sum is None:
                    swa_sum = {
                        key: torch.zeros_like(value, dtype=torch.float32, device="cpu")
                        for key, value in state.items()
                        if value.is_floating_point()
                    }
                for key, value in state.items():
                    if value.is_floating_point():
                        swa_sum[key] += value.detach().float().cpu()
                swa_count += 1
            if epoch in snapshot_epochs:
                index = snapshot_epochs.index(epoch) + 1
                path = checkpoint_dir / _checkpoint_name(index, cfg.mode)
                save_checkpoint(
                    path,
                    model,
                    cfg.arch,
                    epoch,
                    {"top1": val["top1"] if val is not None else 0.0},
                    cfg.to_dict(),
                    {"cycle": index},
                )
                checkpoint_paths.append(path)
        final_path = checkpoint_dir / "final.pt"
        final_val = evaluate(compiled, val_loader, DEVICE, cfg.amp)
        save_checkpoint(final_path, model, cfg.arch, cfg.epochs, {"top1": final_val["top1"]}, cfg.to_dict())
        if cfg.mode == "swa" and swa_sum is not None and swa_count > 0:
            import shutil as _shutil
            _shutil.copyfile(final_path, checkpoint_dir / "final_pre_swa.pt")
            current = model.state_dict()
            averaged = {
                key: (swa_sum[key] / swa_count).to(dtype=current[key].dtype) if key in swa_sum else current[key]
                for key in current
            }
            model.load_state_dict(averaged)
            recompute_bn_statistics(model, train_loader, DEVICE, batches=100)
            swa_val = evaluate(model, val_loader, DEVICE, cfg.amp)
            swa_path = checkpoint_dir / "swa.pt"
            save_checkpoint(swa_path, model, cfg.arch, cfg.epochs, {"top1": swa_val["top1"]}, cfg.to_dict(), {"swa_epochs": swa_count})
            checkpoint_paths = [swa_path]
        elif not checkpoint_paths:
            checkpoint_paths = [final_path]

    wall_time = time.perf_counter() - started
    summary = _evaluate_checkpoints(cfg, checkpoint_paths, val_loader, test_loader, run_dir)
    summary.update(
        {
            "wall_time_s": wall_time,
            "peak_vram_mb": peak_vram_mb(),
            "val_fraction": cfg.val_fraction,
            "train_fraction": cfg.train_fraction,
            "batch_size": cfg.batch_size,
            "model_label": MODEL_LABELS.get(cfg.arch, cfg.arch),
            "epoch_seconds_mean": wall_time / cfg.epochs,
            "config": cfg.to_dict(),
        }
    )
    write_json(run_dir / "summary.json", summary)
    print(
        f"[{cfg.run_id}] finished in {wall_time/60:.1f} min; "
        f"best individual test top1={max(v['test_top1'] for v in summary['individual'].values()):.2f}; "
        f"ensemble top1={summary['last_m'][-1]['test_top1']:.2f}",
        flush=True,
    )
    return summary
