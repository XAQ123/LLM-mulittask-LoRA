"""Run M0 sanity checks for SampleGuard-LoRA.

This script covers tracker items R001-R003 without requiring GPU or PyTorch:
- R001: per-sample LoRA gradient smoke test on a toy model.
- R002: guarded projection constraint test with synthetic gradients.
- R003: runtime profile of vanilla vs SampleGuard toy LoRA training.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sampleguard_lora.projection import (  # noqa: E402
    assert_projection_constraints,
    guarded_project,
    normalize,
)
from sampleguard_lora.toy_lora import (  # noqa: E402
    batch_lora_grad,
    generate_multitask_data,
    init_state,
    per_sample_lora_grads,
    run_toy_training,
)


def projection_constraint_test(seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    q0 = normalize(rng.normal(size=32))
    q1 = normalize(rng.normal(size=32))
    q2 = normalize(rng.normal(size=32))
    original = 1.2 * q0 - 0.8 * q1 - 0.4 * q2 + 0.05 * rng.normal(size=32)
    refs = {0: q0, 1: q1, 2: q2}
    projected, stats = guarded_project(
        original,
        refs,
        source_task=0,
        tau=0.0,
        epsilon=0.0,
        rho=0.5,
        mode="hard",
        max_passes=8,
    )
    assert stats.conflict_tasks, "expected at least one synthetic conflict"
    assert_projection_constraints(
        projected,
        original,
        refs,
        source_task=0,
        conflict_tasks=stats.conflict_tasks,
        epsilon=0.0,
        rho=0.5,
        atol=1e-6,
    )
    return {
        "passed": True,
        "conflict_tasks": list(stats.conflict_tasks),
        "delta_norm": stats.delta_norm,
        "source_dot_before": stats.source_dot_before,
        "source_dot_after": stats.source_dot_after,
    }


def per_sample_gradient_test(seed: int) -> dict[str, object]:
    data = generate_multitask_data(n_per_task=8, dim=12, seed=seed)
    state = init_state(dim=12, rank=3, alpha=6.0, seed=seed + 1)
    x = data["x"][:12]
    y = data["y"][:12]
    per_grads, logits, losses = per_sample_lora_grads(state, x, y)
    mean_grad = per_grads.mean(axis=0)
    batch_grad = batch_lora_grad(state, x, y)
    max_abs_diff = float(np.max(np.abs(mean_grad - batch_grad)))
    if max_abs_diff > 1e-12:
        raise AssertionError(f"per-sample mean != batch gradient: {max_abs_diff}")
    return {
        "passed": True,
        "n_samples": int(len(x)),
        "grad_dim": int(per_grads.shape[1]),
        "max_abs_diff": max_abs_diff,
        "mean_loss": float(np.mean(losses)),
        "logit_std": float(np.std(logits)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    gradient_test = per_sample_gradient_test(args.seed)
    projection_test = projection_constraint_test(args.seed + 100)
    vanilla = run_toy_training("vanilla", seed=args.seed, steps=args.steps)
    sampleguard = run_toy_training("sampleguard", seed=args.seed, steps=args.steps)

    results = {
        "timestamp": timestamp,
        "runs_covered": ["R001", "R002", "R003"],
        "gradient_test": gradient_test,
        "projection_test": projection_test,
        "vanilla": vanilla,
        "sampleguard": sampleguard,
        "summary": {
            "all_passed": bool(
                gradient_test["passed"]
                and projection_test["passed"]
                and vanilla["loss_delta"] < 0.0
                and sampleguard["loss_delta"] < 0.0
            ),
            "vanilla_loss_delta": vanilla["loss_delta"],
            "sampleguard_loss_delta": sampleguard["loss_delta"],
            "sampleguard_projection_ratio": sampleguard["projection_ratio"],
            "vanilla_grad_seconds": vanilla["profile"]["grad_seconds"],
            "sampleguard_grad_seconds": sampleguard["profile"]["grad_seconds"],
            "sampleguard_projection_seconds": sampleguard["profile"]["projection_seconds"],
        },
    }

    versioned = args.out_dir / f"m0_sanity_{timestamp}.json"
    latest = args.out_dir / "m0_sanity_latest.json"
    versioned.write_text(json.dumps(results, indent=2), encoding="utf-8")
    latest.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["summary"], indent=2))
    print(f"Wrote {versioned}")
    print(f"Wrote {latest}")


if __name__ == "__main__":
    main()
