"""Toy LoRA training loop used for M0 sanity checks."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np

from .projection import ProjectionStats, guarded_project


Array = np.ndarray


@dataclass
class ToyLoRAState:
    w0: Array
    a: Array
    b: Array
    alpha: float

    @property
    def scale(self) -> float:
        return self.alpha / float(self.a.shape[0])

    @property
    def w_eff(self) -> Array:
        return self.w0 + self.scale * (self.b @ self.a)

    def flatten_grads(self, grad_a: Array, grad_b: Array) -> Array:
        return np.concatenate([grad_a.reshape(-1), grad_b.reshape(-1)])

    def unflatten_grads(self, flat: Array) -> tuple[Array, Array]:
        a_size = self.a.size
        grad_a = flat[:a_size].reshape(self.a.shape)
        grad_b = flat[a_size:].reshape(self.b.shape)
        return grad_a, grad_b


def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def bce_loss(logits: Array, labels: Array) -> float:
    probs = sigmoid(logits)
    return float(
        -np.mean(labels * np.log(probs + 1e-12) + (1.0 - labels) * np.log(1.0 - probs + 1e-12))
    )


def generate_multitask_data(
    n_per_task: int = 200,
    dim: int = 16,
    n_tasks: int = 3,
    seed: int = 0,
    directions: Array | None = None,
) -> dict[str, Array]:
    """Create three small binary tasks with controlled conflict.

    Task 0 uses direction v, task 1 uses approximately -v, and task 2 uses a
    partially orthogonal direction. This makes cross-task conflict easy to
    observe without external datasets.
    """

    rng = np.random.default_rng(seed)
    if directions is None:
        v = rng.normal(size=dim)
        v = v / np.linalg.norm(v)
        u = rng.normal(size=dim)
        u = u - np.dot(u, v) * v
        u = u / np.linalg.norm(u)
        direction_list = [v, -v + 0.15 * u, 0.45 * v + 0.9 * u]
        direction_list = [
            direction / np.linalg.norm(direction) for direction in direction_list[:n_tasks]
        ]
    else:
        direction_list = [direction / np.linalg.norm(direction) for direction in directions[:n_tasks]]

    xs: list[Array] = []
    ys: list[Array] = []
    tasks: list[Array] = []
    for task, direction in enumerate(direction_list):
        x = rng.normal(size=(n_per_task, dim))
        margin = x @ direction + 0.20 * rng.normal(size=n_per_task)
        y = (margin > 0.0).astype(float)
        xs.append(x)
        ys.append(y)
        tasks.append(np.full(n_per_task, task, dtype=int))

    return {
        "x": np.concatenate(xs, axis=0),
        "y": np.concatenate(ys, axis=0),
        "task": np.concatenate(tasks, axis=0),
        "directions": np.stack(direction_list, axis=0),
    }


def init_state(dim: int, rank: int, alpha: float, seed: int) -> ToyLoRAState:
    rng = np.random.default_rng(seed)
    w0 = 0.05 * rng.normal(size=(1, dim))
    a = 0.02 * rng.normal(size=(rank, dim))
    b = 0.02 * rng.normal(size=(1, rank))
    return ToyLoRAState(w0=w0, a=a, b=b, alpha=alpha)


def per_sample_lora_grads(state: ToyLoRAState, x: Array, y: Array) -> tuple[Array, Array, Array]:
    """Return flattened per-sample LoRA gradients, logits, and losses."""

    logits = (x @ state.w_eff.T).reshape(-1)
    probs = sigmoid(logits)
    dz = probs - y
    flat_grads = []
    losses = []
    for xi, dzi, yi, logit in zip(x, dz, y, logits):
        grad_w = dzi * xi.reshape(1, -1)
        grad_b = state.scale * (grad_w @ state.a.T)
        grad_a = state.scale * (state.b.T @ grad_w)
        flat_grads.append(state.flatten_grads(grad_a, grad_b))
        losses.append(bce_loss(np.asarray([logit]), np.asarray([yi])))
    return np.stack(flat_grads, axis=0), logits, np.asarray(losses)


def batch_lora_grad(state: ToyLoRAState, x: Array, y: Array) -> Array:
    grads, _, _ = per_sample_lora_grads(state, x, y)
    return grads.mean(axis=0)


def apply_flat_grad(state: ToyLoRAState, flat_grad: Array, lr: float) -> None:
    grad_a, grad_b = state.unflatten_grads(flat_grad)
    state.a -= lr * grad_a
    state.b -= lr * grad_b


def task_metrics(state: ToyLoRAState, data: dict[str, Array]) -> dict[str, float]:
    x, y, task = data["x"], data["y"], data["task"]
    logits = (x @ state.w_eff.T).reshape(-1)
    preds = (sigmoid(logits) >= 0.5).astype(float)
    out: dict[str, float] = {"loss": bce_loss(logits, y), "acc": float(np.mean(preds == y))}
    for t in sorted(set(task.tolist())):
        mask = task == t
        out[f"task_{t}_loss"] = bce_loss(logits[mask], y[mask])
        out[f"task_{t}_acc"] = float(np.mean(preds[mask] == y[mask]))
    return out


def _sample_balanced_batch(
    rng: np.random.Generator,
    data: dict[str, Array],
    per_task: int,
) -> Array:
    indices = []
    for task in sorted(set(data["task"].tolist())):
        pool = np.flatnonzero(data["task"] == task)
        indices.extend(rng.choice(pool, size=per_task, replace=False).tolist())
    rng.shuffle(indices)
    return np.asarray(indices, dtype=int)


def run_toy_training(
    method: Literal["vanilla", "sampleguard"],
    seed: int = 0,
    steps: int = 200,
    dim: int = 16,
    rank: int = 4,
    alpha: float = 8.0,
    lr: float = 0.3,
    batch_per_task: int = 12,
    tau: float = 0.0,
    rho: float = 0.5,
    beta: float = 0.9,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    train = generate_multitask_data(n_per_task=240, dim=dim, seed=seed)
    eval_data = generate_multitask_data(
        n_per_task=120,
        dim=dim,
        seed=seed + 10_000,
        directions=train["directions"],
    )
    state = init_state(dim=dim, rank=rank, alpha=alpha, seed=seed + 42)

    task_refs: dict[int, Array] = {}
    projection_stats: list[ProjectionStats] = []
    profile = {"grad_seconds": 0.0, "projection_seconds": 0.0, "update_seconds": 0.0}
    initial_metrics = task_metrics(state, eval_data)

    for _ in range(steps):
        batch_idx = _sample_balanced_batch(rng, train, batch_per_task)
        x_b = train["x"][batch_idx]
        y_b = train["y"][batch_idx]
        task_b = train["task"][batch_idx]

        t0 = perf_counter()
        per_grads, _, _ = per_sample_lora_grads(state, x_b, y_b)
        profile["grad_seconds"] += perf_counter() - t0

        t1 = perf_counter()
        for task_id in sorted(set(task_b.tolist())):
            mean_grad = per_grads[task_b == task_id].mean(axis=0)
            if task_id not in task_refs:
                task_refs[task_id] = mean_grad.copy()
            else:
                task_refs[task_id] = beta * task_refs[task_id] + (1.0 - beta) * mean_grad

        if method == "sampleguard":
            corrected = []
            for grad, source_task in zip(per_grads, task_b):
                projected, stats = guarded_project(
                    grad,
                    task_refs,
                    source_task=int(source_task),
                    tau=tau,
                    rho=rho,
                    mode="hard",
                )
                corrected.append(projected)
                projection_stats.append(stats)
            update_grad = np.stack(corrected, axis=0).mean(axis=0)
        else:
            update_grad = per_grads.mean(axis=0)
        profile["projection_seconds"] += perf_counter() - t1

        t2 = perf_counter()
        apply_flat_grad(state, update_grad, lr=lr)
        profile["update_seconds"] += perf_counter() - t2

    final_metrics = task_metrics(state, eval_data)
    projected_count = sum(1 for stat in projection_stats if stat.was_projected)
    conflict_count = sum(len(stat.conflict_tasks) for stat in projection_stats)
    total_seen = len(projection_stats)
    return {
        "method": method,
        "seed": seed,
        "steps": steps,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "loss_delta": final_metrics["loss"] - initial_metrics["loss"],
        "profile": profile,
        "projection_ratio": (projected_count / total_seen) if total_seen else 0.0,
        "mean_conflicts_per_sample": (conflict_count / total_seen) if total_seen else 0.0,
        "n_projected": projected_count,
        "n_samples_considered": total_seen,
    }
