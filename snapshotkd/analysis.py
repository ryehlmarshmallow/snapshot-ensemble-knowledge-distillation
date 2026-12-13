"""Offline analysis of cached run artifacts.

All functions read ``results/runs/<run_id>/eval/{val,test}_logits.npz`` and the
matching ``summary.json``.  They never retrain or re-run a network, which keeps
the diagnostic analysis independent of the GPU queue.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .metrics import (
    accuracy,
    disagreement_matrix,
    ensemble_logits,
    error_rate,
    expected_calibration_error,
    mean_confidence,
    mean_entropy,
    nll,
    pairwise_correlation,
    predictive_entropy,
    softmax,
)

COARSE_MAP_PATH = Path("results/metadata/cifar100_fine_to_coarse.json")
CANONICAL_PATH = Path("results/canonical_metrics.json")


def run_dir(run_id: str) -> Path:
    return Path("results/runs") / run_id


def load_canonical() -> dict[str, Any]:
    """Canonical metric table rebuilt from cached test logits by
    ``scripts/reconcile_metrics.py``.  This is the single source of truth for
    every number in the report and the deck."""
    return json.loads(CANONICAL_PATH.read_text())


def canonical_run(run_id: str) -> dict[str, Any] | None:
    return load_canonical()["runs"].get(run_id)


def canonical_final(run_id: str) -> dict[str, Any] | None:
    run = canonical_run(run_id)
    return None if run is None else run["final"]


def load_summary(run_id: str) -> dict[str, Any]:
    return json.loads((run_dir(run_id) / "summary.json").read_text())


def load_logits(run_id: str, split: str = "test") -> tuple[dict[str, np.ndarray], np.ndarray]:
    path = run_dir(run_id) / "eval" / f"{split}_logits.npz"
    with np.load(path) as data:
        labels = data["labels"].astype(np.int64)
        keys = sorted(key for key in data.files if key != "labels")
        return {key: data[key].astype(np.float32) for key in keys}, labels


def member_names(run_id: str) -> list[str]:
    logits, _ = load_logits(run_id)
    return sorted(logits)


def metric_row(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    scores = accuracy(logits, labels)
    return {
        "top1": float(scores["top1"]),
        "top5": float(scores["top5"]),
        "error": error_rate(logits, labels),
        "nll": nll(logits, labels),
        "ece": expected_calibration_error(logits, labels),
        "mean_entropy": mean_entropy(logits),
        "mean_confidence": mean_confidence(logits),
    }


def ensemble_curve(
    logits: dict[str, np.ndarray],
    labels: np.ndarray,
    selection: str = "last",
) -> list[dict[str, float]]:
    keys = sorted(logits)
    curve: list[dict[str, float]] = []
    for size in range(1, len(keys) + 1):
        chosen = keys[:size] if selection == "cumulative" else keys[-size:]
        averaged = ensemble_logits([logits[key] for key in chosen], mode="prob")
        row = metric_row(averaged, labels)
        row["m"] = size
        row["members"] = ",".join(chosen)
        curve.append(row)
    return curve


def diversity_stats(logits: dict[str, np.ndarray], labels: np.ndarray) -> dict[str, Any]:
    keys = sorted(logits)
    members = [logits[key] for key in keys]
    return {
        "members": keys,
        "correlation": pairwise_correlation(members).tolist(),
        "disagreement": disagreement_matrix(members).tolist(),
        "oracle_top1": float(
            (
                np.stack([member.argmax(axis=1) for member in members], axis=1)
                == labels[:, None]
            ).any(axis=1).mean()
            * 100.0
        ),
    }


def calibration_bins(logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[dict[str, float]]:
    probs = softmax(logits)
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float]] = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if not np.any(mask):
            continue
        bins.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "confidence": float(confidence[mask].mean() * 100.0),
                "accuracy": float(correct[mask].mean() * 100.0),
                "count": int(mask.sum()),
            }
        )
    return bins


def _coarse_map() -> np.ndarray:
    mapping = json.loads(COARSE_MAP_PATH.read_text())
    return np.array([mapping[str(index)] for index in range(100)], dtype=np.int64)


def superclass_breakdown(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Split errors into intra-superclass and inter-superclass confusions."""
    coarse = _coarse_map()
    predictions = logits.argmax(axis=1)
    wrong = predictions != labels
    same_coarse = coarse[predictions] == coarse[labels]
    intra = wrong & same_coarse
    inter = wrong & ~same_coarse
    errors = int(wrong.sum())
    return {
        "n": int(len(labels)),
        "errors": errors,
        "intra_superclass": int(intra.sum()),
        "inter_superclass": int(inter.sum()),
        "intra_share": float(intra.sum() / errors) if errors else 0.0,
        "inter_share": float(inter.sum() / errors) if errors else 0.0,
        "error_rate": float(errors / len(labels) * 100.0),
    }


def per_class_error(logits: np.ndarray, labels: np.ndarray) -> list[dict[str, float]]:
    predictions = logits.argmax(axis=1)
    rows: list[dict[str, float]] = []
    for cls in range(100):
        mask = labels == cls
        if not np.any(mask):
            continue
        rows.append(
            {
                "class": cls,
                "count": int(mask.sum()),
                "error_rate": float((predictions[mask] != cls).mean() * 100.0),
            }
        )
    return rows


def top_confusions(logits: np.ndarray, labels: np.ndarray, top_k: int = 15) -> list[dict[str, Any]]:
    predictions = logits.argmax(axis=1)
    counts: dict[tuple[int, int], int] = {}
    for true, predicted in zip(labels, predictions):
        if true == predicted:
            continue
        counts[(int(true), int(predicted))] = counts.get((int(true), int(predicted)), 0) + 1
    ordered = sorted(counts.items(), key=lambda item: -item[1])[:top_k]
    return [
        {"true": int(true), "predicted": int(predicted), "count": int(count)}
        for (true, predicted), count in ordered
    ]


def aggregate(run_ids: Iterable[str], split: str = "test") -> dict[str, Any]:
    """Collect individual, last-m, cumulative, and diversity metrics for runs."""
    table: dict[str, Any] = {}
    for run_id in run_ids:
        logits, labels = load_logits(run_id, split)
        summary = load_summary(run_id)
        keys = sorted(logits)
        last = None
        if len(keys) > 1:
            averaged = ensemble_logits([logits[key] for key in keys], mode="prob")
            last = metric_row(averaged, labels)
        table[run_id] = {
            "config": summary.get("config", {}),
            "wall_time_s": summary.get("wall_time_s"),
            "params": summary.get("params"),
            "individual": {key: metric_row(logits[key], labels) for key in keys},
            "ensemble_last": last,
            "ensemble_cumulative": ensemble_curve(logits, labels, "cumulative") if len(keys) > 1 else None,
            "ensemble_last_curve": ensemble_curve(logits, labels, "last") if len(keys) > 1 else None,
            "diversity": diversity_stats(logits, labels) if len(keys) > 1 else None,
            "superclass": {key: superclass_breakdown(logits[key], labels) for key in keys},
        }
        if len(keys) > 1:
            averaged = ensemble_logits([logits[key] for key in keys], mode="prob")
            table[run_id]["superclass"]["ensemble"] = superclass_breakdown(averaged, labels)
    return table


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
