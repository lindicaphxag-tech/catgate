"""Gated on-policy distillation (OPD).

In OPD the student samples trajectories from its own policy and is trained
toward the teacher on those states. The known failure is that the teacher is
worse than the student on a subset of the sampled state distribution; distilling
there adds gradient noise and can lower the student's return. CAT gates per
context bucket using the same advantage certificate.
"""

from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np

from ..gate import AdvantageGate


def token_advantage(
    student_logprob: Sequence[float],
    teacher_logprob: Sequence[float],
) -> np.ndarray:
    """Per-token advantage: positive when the teacher assigns higher probability
    to the token the student actually sampled."""
    return np.asarray(teacher_logprob, dtype=float) - np.asarray(student_logprob, dtype=float)


def fit_context_gate(
    student_logprob: Sequence[float],
    teacher_logprob: Sequence[float],
    bucket_ids: Sequence[Hashable],
    *,
    tau: float = 0.0,
    delta: float = 0.05,
    loss_bound: float = 20.0,
    min_n: int = 20,
) -> AdvantageGate:
    """Fit a certificate per context bucket on calibration rollouts."""
    z = token_advantage(student_logprob, teacher_logprob)
    gate = AdvantageGate(tau=tau, delta=delta, loss_bound=loss_bound, min_n=min_n)
    gate.fit(bucket_ids, np.zeros_like(z), -z)
    return gate


def gated_kl(
    student_logprob: Sequence[float],
    teacher_logprob: Sequence[float],
    bucket_ids: Sequence[Hashable],
    gate: AdvantageGate,
) -> tuple:
    """Mean clipped log-prob gap over certified-open buckets.

    This is the REINFORCE-style surrogate: ``-sum_t g(bucket_t) * (lp_t - lp_s)``
    with the gate frozen during the update. Returns ``(objective, diagnostics)``.
    """
    z = token_advantage(student_logprob, teacher_logprob)
    mask = gate.mask(bucket_ids)
    if not mask.any():
        return 0.0, {"kd_fraction": 0.0, "gated_tokens": 0, "mean_advantage": 0.0}
    objective = float(-np.mean(z[mask]))
    diagnostics = {
        "kd_fraction": float(mask.mean()),
        "gated_tokens": int(mask.sum()),
        "mean_advantage": float(np.mean(z[mask])),
    }
    return objective, diagnostics
