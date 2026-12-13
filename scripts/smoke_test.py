"""End-to-end smoke test on a small stratified subset of CIFAR-100.

Verifies shapes, AMP, snapshot checkpointing, cached-logit evaluation, and the
knowledge-distillation path for every architecture without launching a real
experiment.  Run with ``uv run python scripts/smoke_test.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.config import KDConfig, TrainConfig
from snapshotkd.data import make_loaders
from snapshotkd.engine import collect_logits, set_seed
from snapshotkd.kd import run_kd
from snapshotkd.models import build_model, count_parameters
from snapshotkd.trainer import run_supervised


def check_architectures() -> None:
    loaders = make_loaders(batch_size=64, seed=0, num_workers=2, train_fraction=0.01)
    train_loader = loaders[0]
    images, targets = next(iter(train_loader))
    for name, batch_size in [
        ("densenet40", 64),
        ("densenet100", 32),
        ("wrn32_4", 64),
        ("resnet20", 64),
        ("mobilenetv2", 64),
    ]:
        model = build_model(name).cuda()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        batch_images = images[:batch_size].cuda()
        batch_targets = targets[:batch_size].cuda()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(model(batch_images), batch_targets)
            loss.backward()
            optimizer.step()
        assert torch.isfinite(loss), name
        logits = model(batch_images)
        assert logits.shape == (batch_size, 100), (name, logits.shape)
        print(f"  {name}: params={count_parameters(model):,} loss={float(loss.detach()):.4f}")
        del model, optimizer
        torch.cuda.empty_cache()


def main() -> None:
    set_seed(0)
    print("1) architecture forward/backward checks")
    check_architectures()

    print("2) tiny snapshot-ensemble run (DenseNet-40)")
    cfg = TrainConfig(
        run_id="_smoke_snapshot",
        arch="densenet40",
        mode="snapshot",
        epochs=2,
        cycles=2,
        lr=0.2,
        batch_size=64,
        seed=0,
        num_workers=2,
        train_fraction=0.01,
        compile=False,
        notes="smoke test",
    )
    summary = run_supervised(cfg, overwrite=True)
    assert len(summary["checkpoints"]) == 2, summary["checkpoints"]
    assert summary["last_m"][-1]["test_top1"] >= 0.0

    print("3) tiny scratch student run")
    scratch = KDConfig(
        run_id="_smoke_scratch",
        student_arch="resnet20",
        teacher_run_ids=[],
        teacher_labels=[],
        regime="scratch",
        epochs=1,
        num_workers=2,
        train_fraction=0.01,
        compile=False,
    )
    run_kd(scratch, overwrite=True)

    print("4) tiny ensemble-KD student run")
    kd = KDConfig(
        run_id="_smoke_kd",
        student_arch="resnet20",
        teacher_run_ids=["_smoke_snapshot"],
        teacher_labels=["densenet40"],
        regime="ensemble_kd",
        teacher_selection="snapshots",
        epochs=1,
        temperature=4.0,
        gamma=0.9,
        num_workers=2,
        train_fraction=0.01,
        compile=False,
    )
    run_kd(kd, overwrite=True)
    print("smoke test passed")


if __name__ == "__main__":
    main()
