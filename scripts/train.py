"""Train one supervised model / snapshot ensemble.

Examples
--------
python scripts/train.py --run-id p1_dn40_snap_a02 --arch densenet40 \
    --mode snapshot --epochs 300 --cycles 6 --lr 0.2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.config import TrainConfig
from snapshotkd.trainer import run_supervised


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arch", required=True, choices=["densenet40", "densenet100", "wrn32_4", "resnet20", "mobilenetv2"])
    parser.add_argument("--mode", default="single", choices=["single", "nocycle", "singlecycle", "snapshot", "swa"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--snapshot-epochs", type=int, nargs="*", default=None)
    parser.add_argument("--swa-start", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        run_id=args.run_id,
        arch=args.arch,
        mode=args.mode,
        epochs=args.epochs,
        cycles=args.cycles,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        seed=args.seed,
        val_fraction=args.val_fraction,
        train_fraction=args.train_fraction,
        num_workers=args.num_workers,
        snapshot_epochs=args.snapshot_epochs or [],
        swa_start=args.swa_start,
        eval_every=args.eval_every,
        amp=not args.no_amp,
        grad_checkpoint=args.grad_checkpoint,
        compile=not args.no_compile,
        notes=args.notes,
    )
    summary = run_supervised(cfg, overwrite=args.overwrite)
    print(json.dumps({"run_id": summary["run_id"], "wall_time_s": summary["wall_time_s"]}, indent=2))


if __name__ == "__main__":
    main()
