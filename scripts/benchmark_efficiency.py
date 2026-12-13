"""Measure deployment cost: parameters, FLOPs, latency, and peak memory.

Hardware-dependent numbers are collected on the same RTX 4060 Laptop GPU used
for training, in bfloat16 autocast, after warm-up.  Hardware-independent
parameter and FLOP counts are reported alongside so that the accuracy /
efficiency frontier is not tied to this particular machine.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.models import MODEL_LABELS, build_model, count_parameters

MODELS = ["densenet40", "wrn32_4", "densenet100", "resnet20", "mobilenetv2"]


def measure_latency(model: torch.nn.Module, batch_size: int, device: torch.device, runs: int) -> float:
    model.eval()
    images = torch.randn(batch_size, 3, 32, 32, device=device)
    with torch.inference_mode():
        for _ in range(20):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(images)
    torch.cuda.synchronize()
    times: list[float] = []
    with torch.inference_mode():
        for _ in range(runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(images)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    return float(statistics.median(times))


def main() -> None:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    results = []
    for name in MODELS:
        model = build_model(name).to(device)
        parameters = count_parameters(model)
        images = torch.randn(1, 3, 32, 32, device=device)
        with torch.inference_mode(), FlopCounterMode(display=False) as counter:
            model(images)
        flops = int(counter.get_total_flops())

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model(images)
        inference_vram = torch.cuda.max_memory_allocated() / (1024**2)

        latency_1 = measure_latency(model, 1, device, runs=500)
        latency_64 = measure_latency(model, 64, device, runs=200)
        row = {
            "arch": name,
            "label": MODEL_LABELS[name],
            "params": parameters,
            "flops_forward": flops,
            "macs_forward": flops // 2,
            "latency_b1_ms": latency_1,
            "latency_b64_ms": latency_64,
            "throughput_b64_img_s": 64 / (latency_64 / 1000.0),
            "inference_peak_vram_mb": inference_vram,
        }
        results.append(row)
        print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()

    output = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "precision": "bfloat16 autocast",
            "batch_sizes": [1, 64],
            "repeats": {"batch_1": 500, "batch_64": 200},
        },
        "models": results,
    }
    path = Path("results/efficiency.json")
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
