"""Rebuild one canonical metric table for every run from cached test logits.

Motivation
----------
The original reporting path mixed two evaluation code paths:

* ``snapshotkd.metrics.accuracy`` ranked classes with ``np.argsort`` to obtain
  top-1, while ``error_rate`` used ``np.argmax``.  With float16 cached logits a
  non-trivial number of test images have tied maxima, and the two functions
  broke those ties differently.  Top-1 and Error were therefore computed from
  *different* predictions and could sum to more than 100%.

* ``scripts/make_tables.py`` read ``summary.json`` (written at training time
  from the bf16 autocast evaluation) whereas some diagnostics re-read the
  float32 re-evaluation logits when they happened to exist.  That mixed
  precisions across tables.

This script is now the single source of truth for the report and the deck.
For every run it loads the *saved* test logits from
``results/runs/<run_id>/eval/test_logits.npz`` (the bf16-autocast evaluation,
which is the only artifact available for every run), computes every metric
from one prediction vector per checkpoint, and writes:

    results/runs/<run_id>/eval/metrics_canonical.json
    results/canonical_metrics.json

Conventions
-----------
* top-1 accuracy is defined as ``100 - top-1 error`` exactly.
* ensemble logits are ``log(mean_i softmax(z_i))`` (probability averaging).
* ``final`` is the deployment row: the last-m ensemble for multi-snapshot runs,
  the last checkpoint for single-checkpoint runs.
* target-delivery protocol (on-the-fly vs cached clean-image targets) is read
  from each run's ``config.json`` (``teacher_cache_path``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.metrics import (
    accuracy,
    ensemble_logits,
    error_rate,
    expected_calibration_error,
    mean_confidence,
    mean_entropy,
    nll,
    softmax,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "results" / "runs"
OUT_PATH = ROOT / "results" / "canonical_metrics.json"


def _load_logits(run_id: str, split: str = "test") -> tuple[dict[str, np.ndarray], np.ndarray]:
    path = RUN_DIR / run_id / "eval" / f"{split}_logits.npz"
    with np.load(path) as data:
        labels = data["labels"].astype(np.int64)
        keys = sorted(key for key in data.files if key != "labels")
        # float16 storage is unavoidable for runs without a float32 re-eval;
        # casting to float32 here only changes the precision of the softmax,
        # never the prediction rule, which is argmax for every metric.
        return {key: data[key].astype(np.float32) for key in keys}, labels


def _row(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    scores = accuracy(logits, labels)
    err = error_rate(logits, labels)
    return {
        "test_top1": 100.0 - err,
        "test_top5": float(scores["top5"]),
        "test_error": err,
        "test_nll": float(nll(logits, labels)),
        "test_ece": float(expected_calibration_error(logits, labels)),
        "mean_confidence": mean_confidence(logits),
        "mean_entropy": mean_entropy(logits),
    }


def _protocol(config: dict[str, Any]) -> dict[str, Any]:
    cached = bool(config.get("teacher_cache_path"))
    regime = config.get("regime") or ("scratch" if not config.get("teacher_run_ids") else
                                      ("snapshot_kd" if config.get("teacher_selection") == "snapshots" else "single_kd"))
    return {
        "cached_targets": cached,
        "regime": regime,
        "teacher_selection": config.get("teacher_selection"),
        "teacher_run_ids": config.get("teacher_run_ids", []),
        "temperature": config.get("temperature"),
        "gamma": config.get("gamma"),
    }


def build_run(run_id: str) -> dict[str, Any] | None:
    eval_dir = RUN_DIR / run_id / "eval"
    if not (eval_dir / "test_logits.npz").exists():
        return None
    summary = json.loads((RUN_DIR / run_id / "summary.json").read_text())
    config = json.loads((RUN_DIR / run_id / "config.json").read_text()) if (RUN_DIR / run_id / "config.json").exists() else {}

    logits, labels = _load_logits(run_id)
    keys = sorted(logits)
    individual = {key: _row(logits[key], labels) for key in keys}

    last_m: list[dict[str, float]] = []
    cumulative_m: list[dict[str, float]] = []
    for size in range(1, len(keys) + 1):
        last_members = keys[-size:]
        averaged = np.log(np.clip(np.mean([softmax(logits[k]) for k in last_members], axis=0), 1e-12, None)).astype(np.float32)
        row = _row(averaged, labels)
        row["m"] = size
        last_m.append(row)
        cum_members = keys[:size]
        averaged_cum = np.log(np.clip(np.mean([softmax(logits[k]) for k in cum_members], axis=0), 1e-12, None)).astype(np.float32)
        row_cum = _row(averaged_cum, labels)
        row_cum["m"] = size
        cumulative_m.append(row_cum)

    # Validation accuracy is recomputed with the same prediction rule.
    val_logits, val_labels = _load_logits(run_id, "val")
    for key in keys:
        if key in val_logits:
            individual[key]["val_top1"] = float(accuracy(val_logits[key], val_labels)["top1"])
    for key in keys:
        individual[key]["epoch"] = summary.get("individual", {}).get(key, {}).get("epoch")

    final = last_m[-1] if len(keys) > 1 else individual[keys[-1]]
    return {
        "run_id": run_id,
        "arch": summary.get("arch"),
        "mode": summary.get("mode"),
        "params": summary.get("params"),
        "label": summary.get("model_label"),
        "checkpoints": keys,
        "individual": individual,
        "last_m": last_m,
        "cumulative_m": cumulative_m,
        "final": final,
        "protocol": _protocol(config),
        "config": {
            key: config.get(key)
            for key in ("epochs", "cycles", "lr", "batch_size", "temperature", "gamma",
                        "dkd_alpha", "dkd_beta", "seed", "val_fraction", "train_fraction")
        },
        "metric_source": "eval/test_logits.npz (bf16-autocast evaluation; float16 storage)",
    }


def main() -> None:
    payload: dict[str, Any] = {
        "schema": 2,
        "description": (
            "Canonical metrics for the report and deck. Every value is computed from the saved "
            "test logits with a single argmax prediction rule; top-1 = 100 - error exactly."
        ),
        "precision": "bf16-autocast evaluation logits (float16 storage), evaluated in float32",
        "runs": {},
    }
    skipped = []
    for directory in sorted(RUN_DIR.iterdir()):
        if not directory.is_dir() or directory.name.startswith("_"):
            continue
        row = build_run(directory.name)
        if row is None:
            skipped.append(directory.name)
            continue
        payload["runs"][directory.name] = row
        (directory / "eval" / "metrics_canonical.json").write_text(json.dumps(row, indent=2, default=float) + "\n")
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    print(f"wrote {OUT_PATH} with {len(payload['runs'])} runs")
    if skipped:
        print(f"skipped (no cached test logits): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
