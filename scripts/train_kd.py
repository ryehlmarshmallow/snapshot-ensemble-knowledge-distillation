"""Train a compact student, optionally distilled from a teacher ensemble.

Examples
--------
python scripts/train_kd.py --run-id p2_rn20_snapkd_dn40 --student-arch resnet20 \
    --regime ensemble_kd --teacher-run-ids p1_dn40_snap_a02 --teacher-selection snapshots \
    --epochs 200 --temperature 4 --gamma 0.9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.config import KDConfig
from snapshotkd.kd import run_kd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--student-arch", required=True, choices=["resnet20", "mobilenetv2", "densenet40", "wrn32_4", "densenet100"])
    parser.add_argument("--regime", default="scratch", choices=["scratch", "single_kd", "ensemble_kd"])
    parser.add_argument("--teacher-run-ids", nargs="*", default=[])
    parser.add_argument("--teacher-selection", default="single", choices=["single", "snapshots"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--aggregation", default="prob", choices=["prob", "logit", "val_weighted", "inv_entropy", "logit_std_prob"])
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--dkd-alpha", type=float, default=0.0)
    parser.add_argument("--dkd-beta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--teacher-cache-path", default="")
    parser.add_argument("--swa-start", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.regime != "scratch" and not args.teacher_run_ids:
        raise SystemExit("--teacher-run-ids is required for KD regimes")
    cfg = KDConfig(
        run_id=args.run_id,
        student_arch=args.student_arch,
        teacher_run_ids=args.teacher_run_ids,
        teacher_labels=args.teacher_run_ids,
        regime=args.regime,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        temperature=args.temperature,
        gamma=args.gamma,
        aggregation=args.aggregation,
        tau=args.tau,
        dkd_alpha=args.dkd_alpha,
        dkd_beta=args.dkd_beta,
        seed=args.seed,
        val_fraction=args.val_fraction,
        train_fraction=args.train_fraction,
        num_workers=args.num_workers,
        teacher_selection=args.teacher_selection,
        teacher_cache_path=args.teacher_cache_path,
        swa_start=args.swa_start,
        eval_every=args.eval_every,
        amp=not args.no_amp,
        compile=not args.no_compile,
        notes=args.notes,
    )
    summary = run_kd(cfg, overwrite=args.overwrite)
    print(json.dumps({"run_id": summary["run_id"], "wall_time_s": summary["wall_time_s"]}, indent=2))


if __name__ == "__main__":
    main()
