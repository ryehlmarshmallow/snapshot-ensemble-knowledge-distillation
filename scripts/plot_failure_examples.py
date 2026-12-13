"""Qualitative failure examples: single model versus snapshot ensemble.

Selects deterministic test images on which the single model errs and the
ensemble is correct, plus images on which both err, and renders them with the
true and predicted class names and the model confidences.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import CIFAR100

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_logits
from snapshotkd.metrics import ensemble_logits, softmax
from snapshotkd.plotting import apply_style, save_figure

MEAN = np.array([0.5071, 0.4867, 0.4408])
STD = np.array([0.2675, 0.2565, 0.2761])


def denormalize(image: np.ndarray) -> np.ndarray:
    return np.clip(image.transpose(1, 2, 0) * STD + MEAN, 0.0, 1.0)


def main() -> None:
    apply_style()
    single_logits, labels = load_logits("p1_dn40_single_s300")
    ensemble_members, _ = load_logits("p1_dn40_snap_a02_s300")
    single = single_logits["final"]
    ensemble = ensemble_logits([ensemble_members[key] for key in sorted(ensemble_members)], mode="prob")

    single_probs = softmax(single)
    ensemble_probs = softmax(ensemble)
    single_pred = single_probs.argmax(axis=1)
    ensemble_pred = ensemble_probs.argmax(axis=1)
    single_conf = single_probs.max(axis=1) * 100.0
    ensemble_conf = ensemble_probs.max(axis=1) * 100.0

    fixed = np.flatnonzero((single_pred != labels) & (ensemble_pred == labels))
    failed = np.flatnonzero((single_pred != labels) & (ensemble_pred != labels))
    chosen = list(fixed[:3]) + list(failed[:3])
    if not chosen:
        print("no failure examples found")
        return

    dataset = CIFAR100(root="data", train=False, download=True, transform=None)
    names = json.loads(Path("results/metadata/cifar100_class_names.json").read_text())["fine"]
    from snapshotkd.data import build_transform

    transform = build_transform(False)

    fig, axes = plt.subplots(2, 3, figsize=(7.8, 5.4))
    for axis, index in zip(axes.ravel(), chosen):
        image = denormalize(transform(dataset[int(index)][0]).numpy())
        axis.imshow(image)
        axis.axis("off")
        axis.set_title(
            f"true: {names[labels[index]]}\n"
            f"single: {names[single_pred[index]]} ({single_conf[index]:.0f}%)\n"
            f"ens.: {names[ensemble_pred[index]]} ({ensemble_conf[index]:.0f}%)",
            fontsize=8,
        )
    fig.suptitle("Top: corrected by the ensemble. Bottom: both models fail.", fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, hspace=0.35, wspace=0.05)
    save_figure(fig, "fig_failure_examples")
    print(f"wrote results/figures/fig_failure_examples.{{pdf,png}} ({len(chosen)} examples)")


if __name__ == "__main__":
    main()
