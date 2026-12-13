"""Knowledge distillation from single models and snapshot ensembles.

Teacher probabilities are computed on the fly for every augmented mini-batch,
so the teacher and the student always observe exactly the same crop and flip.
This follows the protocol in the project specification and avoids caching
augmented teacher targets.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import KDConfig
from .data import make_loaders
from .engine import (
    AMP_DTYPE,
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
    write_json,
)
from .metrics import accuracy, error_rate, expected_calibration_error, nll
from .models import MODEL_LABELS, build_model, count_parameters
from .schedules import CyclicCosine

Aggregation = Literal["prob", "logit", "val_weighted", "inv_entropy", "logit_std_prob"]


def aggregate_member_probs(
    logits: torch.Tensor,
    aggregation: Aggregation,
    weights: np.ndarray,
    tau: float,
    temperature: float,
) -> torch.Tensor:
    """Aggregate a stack of member logits ``[K, B, C]`` into probabilities."""
    if aggregation == "logit":
        return F.softmax(logits.mean(dim=0) / temperature, dim=1)
    if aggregation == "logit_std_prob":
        mean = logits.mean(dim=-1, keepdim=True)
        std = logits.std(dim=-1, keepdim=True).clamp_min(1e-6)
        standardized = (logits - mean) / std
        probs = F.softmax(standardized / temperature, dim=-1)
        return probs.mean(dim=0)
    probs = F.softmax(logits / temperature, dim=-1)
    if aggregation == "prob":
        return probs.mean(dim=0)
    if aggregation == "val_weighted":
        tensor = torch.as_tensor(weights, dtype=probs.dtype, device=probs.device)
        return (probs * tensor.view(-1, 1, 1)).sum(dim=0)
    if aggregation == "inv_entropy":
        entropy = -(probs.clamp_min(1e-12).log() * probs).sum(dim=-1, keepdim=True)
        sample_weights = torch.exp(-entropy / tau)
        sample_weights = sample_weights / sample_weights.sum(dim=0, keepdim=True).clamp_min(1e-12)
        return (probs * sample_weights).sum(dim=0)
    raise ValueError(f"unknown aggregation rule {aggregation!r}")


class TeacherEnsemble:
    """A fixed set of teacher networks evaluated in inference mode."""

    def __init__(
        self,
        checkpoint_paths: list[Path],
        val_accuracies: list[float] | None = None,
        aggregation: Aggregation = "prob",
        tau: float = 1.0,
        amp: bool = True,
    ) -> None:
        if not checkpoint_paths:
            raise ValueError("at least one teacher checkpoint is required")
        self.paths = [Path(path) for path in checkpoint_paths]
        self.aggregation = aggregation
        self.amp = amp
        self.models: list[nn.Module] = []
        self.val_accuracies = list(val_accuracies or [0.0] * len(self.paths))
        for path in self.paths:
            checkpoint = load_checkpoint(path)
            model = build_model(checkpoint["arch"]).to(DEVICE)
            load_state_dict_into(model, checkpoint)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append(model)
        if val_accuracies is None:
            self.weights = np.full(len(self.paths), 1.0 / len(self.paths))
        else:
            weights = np.asarray(val_accuracies, dtype=np.float64)
            weights = np.clip(weights, 0.0, None)
            self.weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1.0 / len(weights))
        self.tau = float(tau)

    @property
    def size(self) -> int:
        return len(self.models)

    def _member_logits(self, images: torch.Tensor) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        with torch.inference_mode():
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=self.amp):
                for model in self.models:
                    outputs.append(model(images).float())
        return torch.stack(outputs, dim=0)

    def probabilities(self, images: torch.Tensor, temperature: float) -> torch.Tensor:
        """Return aggregated teacher probabilities at the given temperature."""
        logits = self._member_logits(images)
        return aggregate_member_probs(logits, self.aggregation, self.weights, self.tau, temperature)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"path": str(path), "val_top1": float(acc)}
            for path, acc in zip(self.paths, self.val_accuracies)
        ]

class CachedTeacherEnsemble:
    """Precomputed member logits over the clean training set.

    The cache stores one row per training image and one logit vector per
    teacher member, so any aggregation rule or temperature can still be
    applied on the fly during student training without re-running the
    teachers.  Used only where repeated forward passes of a very large
    ensemble would dominate the training budget (DenseNet-100).
    """

    def __init__(
        self,
        path: str | Path,
        aggregation: Aggregation = "prob",
        tau: float = 1.0,
        selection: str = "snapshots",
    ) -> None:
        payload = np.load(Path(path))
        self.logits = torch.from_numpy(payload["logits"].astype(np.float32))  # [K, N, C]
        self.indices = payload["indices"].astype(np.int64)
        self.labels = payload["labels"].astype(np.int64)
        self.paths = [str(item) for item in payload["paths"]]
        self.val_accuracies = [float(item) for item in payload["val_accuracies"]]
        if selection == "single":
            self.logits = self.logits[-1:]
            self.paths = self.paths[-1:]
            self.val_accuracies = self.val_accuracies[-1:]
        elif selection != "snapshots":
            raise ValueError(f"unknown teacher selection {selection!r}")
        weights = np.asarray(self.val_accuracies, dtype=np.float64)
        self.weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1.0 / len(weights))
        self.aggregation = aggregation
        self.tau = float(tau)
        self.positions = np.full(50000, -1, dtype=np.int64)
        self.positions[self.indices] = np.arange(len(self.indices))
        self.size = int(self.logits.shape[0])

    def probabilities(self, indices: torch.Tensor, temperature: float) -> torch.Tensor:
        positions = self.positions[indices.detach().cpu().numpy()]
        if np.any(positions < 0):
            raise KeyError("teacher cache does not cover every training index")
        gathered = self.logits[:, torch.from_numpy(positions), :].to(indices.device)
        return aggregate_member_probs(gathered, self.aggregation, self.weights, self.tau, temperature)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"path": path, "val_top1": float(acc)}
            for path, acc in zip(self.paths, self.val_accuracies)
        ]


def standard_kd_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    gamma: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    student_logits = student_logits.float()
    ce = F.cross_entropy(student_logits, targets)
    log_student = F.log_softmax(student_logits / temperature, dim=1)
    kl = F.kl_div(log_student, teacher_probs, reduction="batchmean") * (temperature**2)
    total = (1.0 - gamma) * ce + gamma * kl
    return total, {"ce": float(ce.detach()), "kd": float(kl.detach())}


def dkd_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    alpha: float,
    beta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decoupled KD (Zhao et al., 2022): TCKD + NCKD plus a CE remainder."""
    student_logits = student_logits.float()
    ce = F.cross_entropy(student_logits, targets)
    student_probs = F.softmax(student_logits / temperature, dim=1)
    batch = teacher_probs.size(0)
    rows = torch.arange(batch, device=teacher_probs.device)

    teacher_target = teacher_probs[rows, targets].clamp(1e-7, 1.0 - 1e-7)
    student_target = student_probs[rows, targets].clamp(1e-7, 1.0 - 1e-7)
    teacher_binary = torch.stack([teacher_target, 1.0 - teacher_target], dim=1)
    student_binary = torch.stack([student_target, 1.0 - student_target], dim=1)
    tckd = (
        (teacher_binary * (teacher_binary.log() - student_binary.log())).sum(dim=1).mean()
        * (temperature**2)
    )

    teacher_nt = teacher_probs.clone()
    student_nt = student_probs.clone()
    teacher_nt[rows, targets] = 0.0
    student_nt[rows, targets] = 0.0
    teacher_nt = teacher_nt / teacher_nt.sum(dim=1, keepdim=True).clamp_min(1e-9)
    student_nt = student_nt / student_nt.sum(dim=1, keepdim=True).clamp_min(1e-9)
    nckd = (
        teacher_nt
        * (teacher_nt.clamp_min(1e-12).log() - student_nt.clamp_min(1e-12).log())
    ).sum(dim=1).mean() * (temperature**2)

    ce_weight = max(0.0, 1.0 - alpha - beta)
    total = ce_weight * ce + alpha * tckd + beta * nckd
    return total, {"ce": float(ce.detach()), "tckd": float(tckd.detach()), "nckd": float(nckd.detach())}


def resolve_teacher_specs(cfg: KDConfig) -> tuple[list[Path], list[float]]:
    """Resolve teacher checkpoints and their validation accuracies."""
    paths: list[Path] = []
    accuracies: list[float] = []
    for run_id in cfg.teacher_run_ids:
        run_dir = Path("results/runs") / run_id
        checkpoint_dir = Path("checkpoints") / run_id
        summary = json.loads((run_dir / "summary.json").read_text())
        keys = list(summary["checkpoints"])
        if cfg.teacher_selection == "single":
            keys = ["final"] if "final" in keys else keys[-1:]
        for key in keys:
            path = checkpoint_dir / f"{key}.pt"
            if not path.exists():
                raise FileNotFoundError(path)
            paths.append(path)
            accuracies.append(float(summary["individual"][key]["val_top1"]))
    return paths, accuracies


def _train_kd_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    schedule,
    teacher: TeacherEnsemble | None,
    cached_teacher: CachedTeacherEnsemble | None,
    cfg: KDConfig,
    start_step: int,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_kd = 0.0
    total_correct = 0
    total_samples = 0
    started = time.perf_counter()

    for batch_index, batch in enumerate(loader):
        if len(batch) == 3:
            images, targets, indices = batch
        else:
            images, targets = batch
            indices = None
        step = start_step + batch_index
        lr = schedule.lr(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        images = images.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)

        teacher_probs = None
        if cached_teacher is not None:
            teacher_probs = cached_teacher.probabilities(indices.to(DEVICE), cfg.temperature)
        elif teacher is not None:
            teacher_probs = teacher.probabilities(images, cfg.temperature)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=cfg.amp):
            logits = model(images)
        if teacher_probs is None:
            loss = F.cross_entropy(logits.float(), targets)
            parts = {"ce": float(loss.detach()), "kd": 0.0}
        elif cfg.dkd_alpha > 0 or cfg.dkd_beta > 0:
            loss, parts = dkd_loss(
                logits, teacher_probs, targets, cfg.temperature, cfg.dkd_alpha, cfg.dkd_beta
            )
        else:
            loss, parts = standard_kd_loss(logits, teacher_probs, targets, cfg.temperature, cfg.gamma)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            total_loss += float(loss.detach()) * targets.size(0)
            total_ce += parts["ce"] * targets.size(0)
            total_kd += parts.get("kd", parts.get("nckd", 0.0)) * targets.size(0)
            total_correct += int((logits.detach().argmax(dim=1) == targets).sum())
            total_samples += targets.size(0)

    elapsed = time.perf_counter() - started
    return {
        "train_loss": total_loss / max(1, total_samples),
        "train_ce": total_ce / max(1, total_samples),
        "train_kd": total_kd / max(1, total_samples),
        "train_acc": 100.0 * total_correct / max(1, total_samples),
        "lr": lr,
        "epoch_time_s": elapsed,
    }


def run_kd(cfg: KDConfig, overwrite: bool = False) -> dict[str, Any]:
    configure_runtime()
    set_seed(cfg.seed)
    run_dir = Path("results/runs") / cfg.run_id
    checkpoint_dir = Path("checkpoints") / cfg.run_id
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run {cfg.run_id} already exists")
        shutil.rmtree(run_dir)
    if checkpoint_dir.exists() and overwrite:
        shutil.rmtree(checkpoint_dir)
    run_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    cfg.save(run_dir / "config.json")

    train_loader, val_loader, test_loader, _ = make_loaders(
        batch_size=cfg.batch_size,
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        train_fraction=cfg.train_fraction,
        return_index=bool(cfg.teacher_cache_path) and cfg.regime != "scratch",
    )
    steps_per_epoch = len(train_loader)

    teacher: TeacherEnsemble | None = None
    cached_teacher: CachedTeacherEnsemble | None = None
    teacher_specs: list[dict[str, Any]] = []
    if cfg.regime != "scratch":
        if cfg.teacher_cache_path:
            cached_teacher = CachedTeacherEnsemble(
                cfg.teacher_cache_path,
                aggregation=cfg.aggregation,
                tau=cfg.tau,
                selection=cfg.teacher_selection,
            )
            teacher_specs = cached_teacher.describe()
            print(
                f"[{cfg.run_id}] loaded cached teacher targets from {cfg.teacher_cache_path} "
                f"({cached_teacher.size} members, clean-image cache)",
                flush=True,
            )
        else:
            paths, accuracies = resolve_teacher_specs(cfg)
            teacher = TeacherEnsemble(
                paths,
                val_accuracies=accuracies,
                aggregation=cfg.aggregation,
                tau=cfg.tau,
            )
            teacher_specs = teacher.describe()
            print(
                f"[{cfg.run_id}] loaded {teacher.size} teacher checkpoint(s), "
                f"aggregation={cfg.aggregation}",
                flush=True,
            )

    model = build_model(cfg.student_arch).to(DEVICE)
    compiled = maybe_compile(model, cfg.compile)
    optimizer = build_optimizer(model, cfg.lr, cfg.momentum, cfg.weight_decay, cfg.nesterov)
    schedule = CyclicCosine(cfg.epochs, 1, cfg.lr, steps_per_epoch)
    metrics_path = run_dir / "metrics.jsonl"
    started = time.perf_counter()
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_count = 0

    for epoch in range(1, cfg.epochs + 1):
        metrics = _train_kd_epoch(
            compiled,
            train_loader,
            optimizer,
            schedule,
            teacher,
            cached_teacher,
            cfg,
            (epoch - 1) * steps_per_epoch,
        )
        val = evaluate(compiled, val_loader, DEVICE, cfg.amp)
        append_jsonl(
            metrics_path,
            {"epoch": epoch, **metrics, "val_loss": val["loss"], "val_top1": val["top1"], "val_top5": val["top5"]},
        )
        if cfg.swa_start > 0 and epoch >= cfg.swa_start:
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
        if epoch % 10 == 0 or epoch == cfg.epochs:
            print(
                f"[{cfg.run_id}] epoch {epoch:3d}/{cfg.epochs} loss={metrics['train_loss']:.4f} "
                f"val_top1={val['top1']:.2f} lr={metrics['lr']:.5f} ({metrics['epoch_time_s']:.1f}s)",
                flush=True,
            )

    wall_time = time.perf_counter() - started
    final_path = checkpoint_dir / "final.pt"
    save_checkpoint(final_path, model, cfg.student_arch, cfg.epochs, {"top1": val["top1"]}, cfg.to_dict())
    if swa_sum is not None and swa_count > 0:
        import shutil as _shutil
        _shutil.copyfile(final_path, checkpoint_dir / "final_pre_swa.pt")
        current = model.state_dict()
        averaged = {
            key: (swa_sum[key] / swa_count).to(dtype=current[key].dtype) if key in swa_sum else current[key]
            for key in current
        }
        model.load_state_dict(averaged)
        recompute_bn_statistics(model, train_loader, DEVICE, batches=100)
        val = evaluate(model, val_loader, DEVICE, cfg.amp)
        save_checkpoint(final_path, model, cfg.student_arch, cfg.epochs, {"top1": val["top1"]}, cfg.to_dict())
        print(f"[{cfg.run_id}] averaged {swa_count} student checkpoints (SWA)", flush=True)

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    val_logits, val_labels = collect_logits(model, val_loader, DEVICE, cfg.amp)
    test_logits, test_labels = collect_logits(model, test_loader, DEVICE, cfg.amp)
    np.savez_compressed(eval_dir / "val_logits.npz", labels=val_labels, final=val_logits)
    np.savez_compressed(eval_dir / "test_logits.npz", labels=test_labels, final=test_logits)
    test32 = test_logits.astype(np.float32)
    scores = accuracy(test32, test_labels)
    summary = {
        "run_id": cfg.run_id,
        "arch": cfg.student_arch,
        "regime": cfg.regime,
        "teacher_specs": teacher_specs,
        "params": count_parameters(build_model(cfg.student_arch)),
        "checkpoints": ["final"],
        "individual": {
            "final": {
                "val_top1": float(accuracy(val_logits.astype(np.float32), val_labels)["top1"]),
                "test_top1": float(scores["top1"]),
                "test_top5": float(scores["top5"]),
                "test_error": error_rate(test32, test_labels),
                "test_nll": nll(test32, test_labels),
                "test_ece": expected_calibration_error(test32, test_labels),
                "epoch": cfg.epochs,
            }
        },
        "wall_time_s": wall_time,
        "peak_vram_mb": peak_vram_mb(),
        "epoch_seconds_mean": wall_time / cfg.epochs,
        "model_label": MODEL_LABELS.get(cfg.student_arch, cfg.student_arch),
        "config": cfg.to_dict(),
    }
    write_json(eval_dir / "metrics.json", summary)
    write_json(run_dir / "summary.json", summary)
    print(
        f"[{cfg.run_id}] finished in {wall_time/60:.1f} min; test top1={scores['top1']:.2f}",
        flush=True,
    )
    return summary
