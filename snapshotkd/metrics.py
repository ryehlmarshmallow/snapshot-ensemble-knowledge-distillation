"""Evaluation metrics used throughout the report.

All functions accept logits or probabilities as NumPy arrays and are therefore
reusable for both live evaluation and cached checkpoint analysis.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def predictions(logits: np.ndarray) -> np.ndarray:
    """Return the single canonical top-1 prediction vector for a logit array.

    Every reported metric must be derived from this one vector.  The earlier
    implementation computed top-1 accuracy with ``np.argsort`` and top-1 error
    with ``np.argmax``; the two tie-break differently, and because the cached
    evaluation logits are stored as float16, ties at the maximum occur on
    roughly 0.5--0.7\\% of test images.  On those images the two code paths
    assigned different predictions, so ``Top-1 + Error`` could exceed 100\\%
    by up to one image fraction.  Using argmax everywhere removes that
    discrepancy by construction.
    """
    return np.asarray(logits).argmax(axis=1)


def accuracy(logits: np.ndarray, labels: np.ndarray, topk: tuple[int, ...] = (1, 5)) -> dict[str, float]:
    labels = np.asarray(labels)
    order = np.argsort(-np.asarray(logits), axis=1)
    result: dict[str, float] = {}
    for k in topk:
        if k == 1:
            # Top-1 is defined as the exact complement of the top-1 error so
            # that the two always sum to 100.00%.
            result["top1"] = 100.0 - error_rate(logits, labels)
        else:
            correct = (order[:, :k] == labels[:, None]).any(axis=1)
            result[f"top{k}"] = float(correct.mean() * 100.0)
    return result


def error_rate(logits: np.ndarray, labels: np.ndarray) -> float:
    predictions_ = predictions(logits)
    return float((predictions_ != np.asarray(labels)).mean() * 100.0)


def nll(logits: np.ndarray, labels: np.ndarray) -> float:
    probs = softmax(logits)
    picked = probs[np.arange(len(labels)), np.asarray(labels)]
    return float(-np.log(np.clip(picked, 1e-12, None)).mean())


def brier(logits: np.ndarray, labels: np.ndarray) -> float:
    probs = softmax(logits)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), np.asarray(labels)] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def expected_calibration_error(
    logits: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    probs = softmax(logits)
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == np.asarray(labels)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if not np.any(mask):
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidence[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece * 100.0)


def predictive_entropy(logits: np.ndarray) -> np.ndarray:
    probs = softmax(logits)
    return -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)


def mean_confidence(logits: np.ndarray) -> float:
    """Mean maximum softmax probability (%), i.e. average top-1 confidence."""
    probs = softmax(logits)
    return float(probs.max(axis=1).mean() * 100.0)


def mean_entropy(logits: np.ndarray) -> float:
    return float(predictive_entropy(logits).mean())


def ensemble_logits(
    logits_list: list[np.ndarray],
    weights: np.ndarray | None = None,
    mode: str = "prob",
) -> np.ndarray:
    """Aggregate member logits.

    ``mode='prob'`` averages temperature-1 softmax outputs (the paper's rule);
    ``mode='logit'`` averages logits and returns the mean logit vector.  The
    caller applies softmax for probabilities.
    """
    stack = np.stack([np.asarray(item, dtype=np.float64) for item in logits_list], axis=0)
    if weights is None:
        weights = np.ones(len(logits_list)) / len(logits_list)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    if mode == "logit":
        return np.tensordot(weights, stack, axes=(0, 0))
    if mode == "prob":
        probs = np.stack([softmax(item) for item in logits_list], axis=0)
        averaged = np.tensordot(weights, probs, axes=(0, 0))
        return np.log(np.clip(averaged, 1e-12, None))
    raise ValueError(f"unknown ensemble mode {mode!r}")


def pairwise_correlation(logits_list: list[np.ndarray]) -> np.ndarray:
    """Pearson correlation between flattened softmax outputs of each pair."""
    probs = [softmax(item).ravel() for item in logits_list]
    count = len(probs)
    matrix = np.eye(count)
    for i in range(count):
        for j in range(i + 1, count):
            corr = float(np.corrcoef(probs[i], probs[j])[0, 1])
            matrix[i, j] = matrix[j, i] = corr
    return matrix


def disagreement_matrix(logits_list: list[np.ndarray]) -> np.ndarray:
    """Fraction of samples on which two members' argmax predictions differ."""
    predictions = [np.asarray(item).argmax(axis=1) for item in logits_list]
    count = len(predictions)
    matrix = np.zeros((count, count))
    for i in range(count):
        for j in range(i + 1, count):
            rate = float((predictions[i] != predictions[j]).mean())
            matrix[i, j] = matrix[j, i] = rate
    return matrix


def oracle_ensemble_accuracy(logits_list: list[np.ndarray], labels: np.ndarray) -> float:
    """Upper bound where any member's correct prediction counts as correct."""
    predictions = np.stack([np.asarray(item).argmax(axis=1) for item in logits_list], axis=1)
    hit = (predictions == np.asarray(labels)[:, None]).any(axis=1)
    return float(hit.mean() * 100.0)
