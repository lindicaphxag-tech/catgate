"""Gated teacher advice for sequential decision agents (embodied sub-policies)."""

from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np

from ..gate import AdvantageGate


def fit_advice_gate(
    bucket_ids: Sequence[Hashable],
    reward_student: Sequence[float],
    reward_teacher: Sequence[float],
    *,
    tau: float = 0.0,
    delta: float = 0.05,
    loss_bound: float = 1.0,
    min_n: int = 20,
) -> AdvantageGate:
    """Fit a certificate per state/task bucket from paired rollout rewards."""
    gate = AdvantageGate(tau=tau, delta=delta, loss_bound=loss_bound, min_n=min_n)
    gate.fit(bucket_ids, -np.asarray(reward_student, dtype=float), -np.asarray(reward_teacher, dtype=float))
    return gate


def gated_advice(
    teacher_actions: np.ndarray,
    student_actions: np.ndarray,
    bucket_ids: Sequence[Hashable],
    gate: AdvantageGate,
) -> np.ndarray:
    """Keep the teacher action only in certified-open buckets."""
    teacher = np.asarray(teacher_actions)
    student = np.asarray(student_actions)
    if teacher.shape != student.shape:
        raise ValueError("teacher_actions and student_actions must have the same shape")
    mask = gate.mask(bucket_ids)
    out = student.copy()
    out[mask] = teacher[mask]
    return out


def advice_coverage(bucket_ids: Sequence[Hashable], gate: AdvantageGate) -> float:
    mask = gate.mask(bucket_ids)
    return float(mask.mean()) if len(mask) else 0.0
