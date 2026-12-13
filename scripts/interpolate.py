"""Parameter-space interpolation between the final model and earlier snapshots.

Reproduces Figure 5 of Huang et al. (2017) and compares two protocols:
raw interpolation of all floating-point tensors (including BatchNorm running
statistics), and interpolation followed by a recomputation of BatchNorm running
statistics on a subset of the training data.  The latter isolates the effect of
the weight-space path from the mismatch of interpolated BN statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.data import make_loaders
from snapshotkd.engine import collect_logits, configure_runtime, load_checkpoint, load_state_dict_into, set_seed
from snapshotkd.metrics import error_rate
from snapshotkd.models import build_model


def interpolate_state_dict(final: dict, other: dict, lam: float) -> dict:
    """Return lam * final + (1 - lam) * other for floating-point tensors."""
    blended = {}
    for key, value in final.items():
        partner = other[key]
        if value.is_floating_point():
            blended[key] = (lam * value.float() + (1.0 - lam) * partner.float()).to(value.dtype)
        else:
            blended[key] = value.clone()
    return blended


def recompute_bn(model: nn.Module, loader, device: torch.device, batches: int = 20) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.reset_running_stats()
    model.train()
    with torch.no_grad():
        for index, (images, _) in enumerate(loader):
            if index >= batches:
                break
            model(images.to(device, non_blocking=True))
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--final-checkpoint", default="final.pt")
    parser.add_argument("--lambda-steps", type=int, default=11)
    parser.add_argument("--bn-batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    configure_runtime()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path("checkpoints") / args.run_id
    final_path = checkpoint_dir / args.final_checkpoint
    if not final_path.exists():
        final_path = checkpoint_dir / "snapshot_06.pt"

    final_checkpoint = load_checkpoint(final_path)
    arch = final_checkpoint["arch"]
    final_state = final_checkpoint["model"]
    final_epoch = int(final_checkpoint.get("epoch", -1))
    snapshot_paths = []
    for path in sorted(checkpoint_dir.glob("snapshot_*.pt")):
        if path == final_path:
            continue
        if int(load_checkpoint(path, map_location="cpu").get("epoch", -2)) == final_epoch:
            continue
        snapshot_paths.append(path)
    if not snapshot_paths:
        raise SystemExit("no earlier snapshots found")

    train_loader, _, test_loader, _ = make_loaders(
        batch_size=64, val_fraction=0.1, seed=args.seed, num_workers=4, train_fraction=1.0
    )

    model = build_model(arch).to(device)
    lambdas = np.linspace(0.0, 1.0, args.lambda_steps)
    results: list[dict] = []

    for snapshot_path in snapshot_paths:
        snapshot_state = load_checkpoint(snapshot_path)["model"]
        distance = float(
            torch.sqrt(
                sum(
                    ((final_state[key].float() - snapshot_state[key].float()) ** 2).sum()
                    for key in final_state
                    if final_state[key].is_floating_point()
                )
            )
        )
        for lam in lambdas:
            blended = interpolate_state_dict(final_state, snapshot_state, float(lam))
            model.load_state_dict(blended)
            model.eval()
            raw_logits, labels = collect_logits(model, test_loader, device, amp=True)
            raw_error = error_rate(raw_logits.astype(np.float32), labels)

            model.load_state_dict(blended)
            recompute_bn(model, train_loader, device, batches=args.bn_batches)
            bn_logits, labels = collect_logits(model, test_loader, device, amp=True)
            bn_error = error_rate(bn_logits.astype(np.float32), labels)

            results.append(
                {
                    "snapshot": snapshot_path.stem,
                    "lambda": float(lam),
                    "raw_error": raw_error,
                    "bn_recomputed_error": bn_error,
                    "weight_distance": distance,
                }
            )
            print(
                f"{args.run_id} {snapshot_path.stem} lambda={lam:.2f} "
                f"raw={raw_error:.2f} bn={bn_error:.2f}",
                flush=True,
            )

    output_dir = Path("results/analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "run_id": args.run_id,
        "arch": arch,
        "final_checkpoint": final_path.name,
        "lambda_steps": args.lambda_steps,
        "results": results,
    }
    (output_dir / f"interpolation_{args.run_id}.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {output_dir / f'interpolation_{args.run_id}.json'}")


if __name__ == "__main__":
    main()
