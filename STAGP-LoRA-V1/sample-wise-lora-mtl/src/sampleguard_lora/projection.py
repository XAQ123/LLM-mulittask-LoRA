"""SampleGuard projection primitives.

The functions here intentionally use NumPy only. They validate the math before
we port the same interface to PyTorch/HuggingFace LoRA training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class ProjectionStats:
    """Diagnostics for one projected sample gradient."""

    was_projected: bool
    conflict_tasks: tuple[int, ...]
    norm_before: float
    norm_after: float
    delta_norm: float
    source_dot_before: float
    source_dot_after: float


def normalize(vec: Array, eps: float = 1e-12) -> Array:
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec)
    return vec / norm


def cosine(a: Array, b: Array, eps: float = 1e-12) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= eps:
        return 0.0
    return float(np.dot(a, b) / (denom + eps))


def _project_halfspace(vec: Array, normal: Array, lower_bound: float, eps: float) -> Array:
    """Project vec onto {h: <h, normal> >= lower_bound}."""

    denom = float(np.dot(normal, normal))
    if denom <= eps:
        return vec
    violation = lower_bound - float(np.dot(vec, normal))
    if violation <= 0.0:
        return vec
    return vec + (violation / (denom + eps)) * normal


def guarded_project(
    gradient: Array,
    task_refs: Mapping[int, Array],
    source_task: int,
    tau: float = 0.0,
    epsilon: float = 0.0,
    rho: float = 0.5,
    mode: str = "hard",
    gamma: float = 1.0,
    max_passes: int = 3,
    eps: float = 1e-12,
) -> tuple[Array, ProjectionStats]:
    """Project one sample gradient away from harmful target-task directions.

    Conflict is detected by cosine(g_i, m_t) < -tau for t != source_task. In
    hard mode we sequentially project onto the protected halfspaces. In soft mode
    we subtract a damped sum of negative components.
    """

    if mode not in {"hard", "soft"}:
        raise ValueError(f"mode must be 'hard' or 'soft', got {mode!r}")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    g = gradient.astype(float, copy=True)
    refs = {task: normalize(ref, eps=eps) for task, ref in task_refs.items()}
    source_ref = refs.get(source_task, np.zeros_like(g))
    source_dot_before = float(np.dot(g, source_ref))
    conflict_tasks = tuple(
        task
        for task, ref in refs.items()
        if task != source_task and cosine(g, ref, eps=eps) < -tau
    )

    h = g.copy()
    if conflict_tasks and mode == "soft":
        for task in conflict_tasks:
            ref = refs[task]
            harmful_dot = min(float(np.dot(h, ref)) + epsilon, 0.0)
            h = h - gamma * harmful_dot * ref
    elif conflict_tasks:
        for _ in range(max_passes):
            before = h.copy()
            for task in conflict_tasks:
                h = _project_halfspace(h, refs[task], -epsilon, eps)
            source_lower = rho * max(source_dot_before, 0.0)
            h = _project_halfspace(h, source_ref, source_lower, eps)
            if np.linalg.norm(h - before) <= 1e-10:
                break

    source_dot_after = float(np.dot(h, source_ref))
    delta_norm = float(np.linalg.norm(h - g))
    stats = ProjectionStats(
        was_projected=bool(delta_norm > 1e-10),
        conflict_tasks=conflict_tasks,
        norm_before=float(np.linalg.norm(g)),
        norm_after=float(np.linalg.norm(h)),
        delta_norm=delta_norm,
        source_dot_before=source_dot_before,
        source_dot_after=source_dot_after,
    )
    return h, stats


def assert_projection_constraints(
    projected: Array,
    original: Array,
    task_refs: Mapping[int, Array],
    source_task: int,
    conflict_tasks: tuple[int, ...],
    epsilon: float = 0.0,
    rho: float = 0.5,
    atol: float = 1e-7,
) -> None:
    """Raise AssertionError if guarded projection constraints are violated."""

    refs = {task: normalize(ref) for task, ref in task_refs.items()}
    for task in conflict_tasks:
        dot = float(np.dot(projected, refs[task]))
        if dot < -epsilon - atol:
            raise AssertionError(f"protected task {task} dot={dot:.6g} < {-epsilon:.6g}")
    source_ref = refs[source_task]
    source_lower = rho * max(float(np.dot(original, source_ref)), 0.0)
    source_dot = float(np.dot(projected, source_ref))
    if source_dot < source_lower - atol:
        raise AssertionError(
            f"source preservation dot={source_dot:.6g} < {source_lower:.6g}"
        )

