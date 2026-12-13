"""Re-evaluate checkpoints in full float32 for the final reported tables.

The training-time evaluation uses bfloat16 autocast and caches float16 logits
for diagnostics.  This script recomputes test and validation logits without
autocast so that the headline reproduction numbers follow the papers'
float32 evaluation protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_summary
from snapshotkd.data import make_loaders
from snapshotkd.engine import DEVICE, collect_logits, configure_runtime, load_checkpoint, load_state_dict_into, set_seed
from snapshotkd.metrics import accuracy, ensemble_logits, error_rate, expected_calibration_error, nll
from snapshotkd.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    configure_runtime()
    set_seed(0)
    summary = load_summary(args.run_id)
    checkpoint_dir = Path("checkpoints") / args.run_id
    keys = summary["checkpoints"]
    _, val_loader, test_loader, _ = make_loaders(batch_size=args.batch_size, seed=0, num_workers=4)
    model = build_model(summary["arch"]).to(DEVICE)
    eval_dir = Path("results/runs") / args.run_id / "eval"
    eval_dir.mkdir(exist_ok=True)

    test_logits = {}
    val_logits = {}
    labels_test = labels_val = None
    individual = {}
    for key in keys:
        checkpoint = load_checkpoint(checkpoint_dir / f"{key}.pt")
        load_state_dict_into(model, checkpoint)
        t_logits, t_labels = collect_logits(model, test_loader, DEVICE, amp=False, output_dtype=np.float32)
        v_logits, v_labels = collect_logits(model, val_loader, DEVICE, amp=False, output_dtype=np.float32)
        test_logits[key] = t_logits
        val_logits[key] = v_logits
        labels_test, labels_val = t_labels, v_labels
        scores = accuracy(t_logits, t_labels)
        individual[key] = {
            "test_top1": float(scores["top1"]),
            "test_top5": float(scores["top5"]),
            "test_error": error_rate(t_logits, t_labels),
            "test_nll": nll(t_logits, t_labels),
            "test_ece": expected_calibration_error(t_logits, t_labels),
            "val_top1": float(accuracy(v_logits, v_labels)["top1"]),
        }
        print(f"{args.run_id} {key}: error={individual[key]['test_error']:.2f}", flush=True)

    np.savez_compressed(eval_dir / "test_logits_fp32.npz", labels=labels_test, **test_logits)
    np.savez_compressed(eval_dir / "val_logits_fp32.npz", labels=labels_val, **val_logits)
    curve = []
    for size in range(1, len(keys) + 1):
        averaged = ensemble_logits([test_logits[key] for key in keys[-size:]], mode="prob")
        curve.append(
            {
                "m": size,
                "test_error": error_rate(averaged, labels_test),
                "test_nll": nll(averaged, labels_test),
                "test_ece": expected_calibration_error(averaged, labels_test),
            }
        )
    output = {
        "run_id": args.run_id,
        "precision": "float32",
        "individual": individual,
        "last_m": curve,
        "cumulative_m": [
            {
                "m": size,
                "test_error": error_rate(
                    ensemble_logits([test_logits[key] for key in keys[:size]], mode="prob"), labels_test
                ),
            }
            for size in range(1, len(keys) + 1)
        ],
    }
    (eval_dir / "metrics_fp32.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {eval_dir / 'metrics_fp32.json'}")


if __name__ == "__main__":
    main()
