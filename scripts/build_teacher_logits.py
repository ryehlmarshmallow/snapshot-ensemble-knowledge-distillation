"""Precompute teacher logits for every training image.

This is used only for teachers whose repeated forward passes would dominate
the student training budget (the 6-member DenseNet-100 snapshot ensemble).
Every member's logit vector is stored, so the aggregation rule and temperature
remain free at student-training time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.config import KDConfig
from snapshotkd.data import make_clean_train_loader
from snapshotkd.kd import TeacherEnsemble, resolve_teacher_specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--selection", default="snapshots", choices=["single", "snapshots"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    cfg = KDConfig(
        run_id=f"_cache_{args.run_id}",
        student_arch="resnet20",
        teacher_run_ids=[args.run_id],
        teacher_labels=[args.run_id],
        regime="ensemble_kd",
        teacher_selection=args.selection,
        seed=args.seed,
    )
    paths, accuracies = resolve_teacher_specs(cfg)
    teacher = TeacherEnsemble(paths, val_accuracies=accuracies, aggregation="prob")
    print(f"loaded {teacher.size} teachers: {[path.name for path in teacher.paths]}", flush=True)

    loader, train_indices = make_clean_train_loader(
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        num_workers=args.num_workers,
        train_fraction=args.train_fraction,
    )

    logits_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    for batch_index, (images, targets, indices) in enumerate(loader):
        member_logits = teacher._member_logits(images.cuda())
        logits_parts.append(member_logits.cpu().numpy().astype(np.float16))
        label_parts.append(targets.numpy().astype(np.int64))
        index_parts.append(indices.numpy().astype(np.int64))
        if (batch_index + 1) % 25 == 0:
            print(f"  batch {batch_index + 1}/{len(loader)}", flush=True)

    logits = np.concatenate(logits_parts, axis=1)
    labels = np.concatenate(label_parts)
    indices = np.concatenate(index_parts)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        logits=logits,
        labels=labels,
        indices=indices,
        paths=np.array([str(path) for path in teacher.paths]),
        val_accuracies=np.array(accuracies, dtype=np.float64),
    )
    print(
        f"wrote {output} with shape {logits.shape}; "
        f"{len(indices)} samples; expected {len(train_indices)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
