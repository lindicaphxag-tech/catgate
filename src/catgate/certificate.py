"""Finite-sample certificates for transfer advantage.

Definitions
-----------
For a *transfer unit* u (a class, a token context bucket, a task family), we
observe paired losses

    z_i = loss_student(x_i, y_i) - loss_teacher(x_i, y_i),  i = 1..n_u

with losses bounded in [0, B], so z_i lies in [-B, B] and has range R = 2B.
The unit advantage is

    Delta_u = E[z_i].

Delta_u > 0 means the teacher is genuinely better than the student on this
unit, which is exactly the condition under which distillation or advice
transfer cannot hurt.

The lower confidence bound below is the empirical Bernstein bound of
Maurer and Pontil (2009), one-sided, with a Bonferroni correction over the
number of units. The resulting guarantee is simultaneous: with probability at
least 1 - delta, *every* unit's bound holds at once, so a gate opened from the
bounds cannot be a false positive more often than delta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Sequence

import numpy as np


@dataclass(frozen=True)
class UnitCertificate:
    """Certificate for a single transfer unit."""

    unit: Hashable
    n: int
    mean: float
    variance: float
    lcb: float
    ucb: float
    delta: float

    @property
    def significant(self) -> bool:
        return self.lcb > 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "unit": str(self.unit),
            "n": self.n,
            "mean": self.mean,
            "variance": self.variance,
            "lcb": self.lcb,
            "ucb": self.ucb,
            "delta": self.delta,
        }


def empirical_bernstein_interval(
    z: Sequence[float],
    delta: float,
    *,
    loss_bound: float = 1.0,
) -> tuple:
    """Two-sided empirical Bernstein interval for a bounded mean.

    ``z`` must lie in ``[-loss_bound, loss_bound]``. Returns ``(lcb, ucb)``.
    Requires ``len(z) >= 2``.
    """
    values = np.asarray(z, dtype=float)
    n = int(values.size)
    if n < 2:
        raise ValueError("empirical Bernstein needs at least 2 observations")
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError("delta must be in (0, 1)")
    bound = float(loss_bound)
    if np.any(np.abs(values) > bound + 1e-12):
        raise ValueError(f"observations exceed the declared loss bound {bound}")

    mean = float(np.mean(values))
    variance = float(np.var(values, ddof=1))
    log_term = math.log(2.0 / delta)
    radius = math.sqrt(2.0 * variance * log_term / n) + 7.0 * (2.0 * bound) * log_term / (3.0 * (n - 1))
    return mean - radius, mean + radius


def certify_units(
    unit_ids: Sequence[Hashable],
    z: Sequence[float],
    *,
    delta: float = 0.05,
    loss_bound: float = 1.0,
    min_n: int = 10,
) -> Dict[Hashable, UnitCertificate]:
    """Simultaneous certificates for all units via a Bonferroni split.

    Units with fewer than ``min_n`` observations are returned with ``lcb = -inf``
    and are therefore never opened.
    """
    ids = np.asarray(list(unit_ids), dtype=object)
    values = np.asarray(z, dtype=float)
    if ids.shape != values.shape:
        raise ValueError("unit_ids and z must have the same length")
    if ids.size == 0:
        raise ValueError("no observations supplied")

    units = sorted({str(u) for u in ids})
    n_units = len(units)
    if n_units == 0:
        raise ValueError("no units supplied")
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError("delta must be in (0, 1)")

    per_unit_delta = delta / n_units
    out: Dict[Hashable, UnitCertificate] = {}
    for unit in units:
        mask = np.array([str(u) == unit for u in ids])
        n = int(mask.sum())
        if n < max(2, min_n):
            out[unit] = UnitCertificate(
                unit=unit,
                n=n,
                mean=float(np.mean(values[mask])) if n else float("nan"),
                variance=float("nan"),
                lcb=-math.inf,
                ucb=math.inf,
                delta=per_unit_delta,
            )
            continue
        lcb, ucb = empirical_bernstein_interval(values[mask], per_unit_delta, loss_bound=loss_bound)
        out[unit] = UnitCertificate(
            unit=unit,
            n=n,
            mean=float(np.mean(values[mask])),
            variance=float(np.var(values[mask], ddof=1)),
            lcb=lcb,
            ucb=ucb,
            delta=per_unit_delta,
        )
    return out


def certify_ucb_decision(
    unit_ids: Sequence[Hashable],
    z: Sequence[float],
    *,
    delta: float = 0.05,
    loss_bound: float = 1.0,
    min_n: int = 10,
) -> Dict[Hashable, UnitCertificate]:
    """Same certificate surface, kept for symmetry with UCB-based callers."""
    return certify_units(unit_ids, z, delta=delta, loss_bound=loss_bound, min_n=min_n)


@dataclass
class Report:
    """Aggregate view of a certificate set."""

    units: Dict[Hashable, UnitCertificate] = field(default_factory=dict)
    tau: float = 0.0
    delta: float = 0.05

    @property
    def total_units(self) -> int:
        return len(self.units)

    def open_units(self) -> List[Hashable]:
        return [u for u, c in self.units.items() if c.lcb > self.tau]

    def closed_units(self) -> List[Hashable]:
        return [u for u, c in self.units.items() if c.lcb <= self.tau]

    def open_mass(self) -> float:
        total = sum(c.n for c in self.units.values())
        opened = sum(c.n for c in self.units.values() if c.lcb > self.tau)
        return opened / total if total else 0.0

    def min_lcb(self) -> float:
        return min((c.lcb for c in self.units.values()), default=float("nan"))

    def to_dict(self) -> Dict[str, object]:
        return {
            "tau": self.tau,
            "delta": self.delta,
            "total_units": self.total_units,
            "open_units": len(self.open_units()),
            "open_mass": self.open_mass(),
            "units": [c.to_dict() for c in self.units.values()],
        }


try:  # optional acceleration; the package itself only requires numpy
    from scipy.stats import beta as _beta
except Exception:  # pragma: no cover
    _beta = None


def binomial_lower_bound(k: int, n: int, delta: float) -> float:
    """Exact Clopper-Pearson one-sided lower bound for a binomial proportion."""
    if n <= 0:
        return 0.0
    if k <= 0:
        return 0.0
    if k >= n:
        return delta ** (1.0 / n)
    if _beta is not None:
        return float(_beta.ppf(delta, k, n - k + 1))

    def sf(p: float) -> float:
        # P(X >= k) under Binomial(n, p)
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        log_p, log_q = math.log(p), math.log1p(-p)
        return math.fsum(
            math.exp(
                math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * log_p + (n - i) * log_q
            )
            for i in range(k, n + 1)
        )

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if sf(mid) < delta:
            lo = mid
        else:
            hi = mid
    return hi


def mcnemar_interval(b: int, c: int, delta: float, n_total: int) -> tuple:
    """Lower and upper bound for the paired advantage from discordant counts.

    ``b`` = student wrong and teacher right, ``c`` = student right and teacher
    wrong. The advantage is ``Delta = (b - c) / n_total``. Conditioning on the
    discordant total ``m = b + c`` and applying an exact binomial lower bound to
    ``b / m`` gives a valid one-sided bound on ``Delta``.
    """
    m = int(b) + int(c)
    if m == 0:
        return 0.0, 0.0
    if n_total <= 0:
        raise ValueError("n_total must be positive")
    p_low = binomial_lower_bound(int(b), m, delta)
    p_high = 1.0 - binomial_lower_bound(int(c), m, delta)
    scale = m / float(n_total)
    return (2.0 * p_low - 1.0) * scale, (2.0 * p_high - 1.0) * scale


@dataclass(frozen=True)
class McNemarCertificate:
    unit: Hashable
    n: int
    b: int
    c: int
    delta: float
    lcb: float
    ucb: float

    @property
    def estimate(self) -> float:
        return (self.b - self.c) / self.n if self.n else float("nan")

    def to_dict(self) -> Dict[str, object]:
        return {
            "unit": str(self.unit),
            "n": self.n,
            "b": self.b,
            "c": self.c,
            "delta": self.delta,
            "lcb": self.lcb,
            "ucb": self.ucb,
            "estimate": self.estimate,
        }


def certify_mcnemar(
    unit_ids: Sequence[Hashable],
    student_wrong: Sequence[float],
    teacher_wrong: Sequence[float],
    *,
    delta: float = 0.05,
    min_n: int = 20,
    tau: float = 0.0,
) -> Dict[Hashable, McNemarCertificate]:
    """Simultaneous McNemar certificates for paired binary outcomes."""
    ids = np.asarray(list(unit_ids), dtype=object)
    sw = np.asarray(student_wrong, dtype=float) > 0.5
    tw = np.asarray(teacher_wrong, dtype=float) > 0.5
    if ids.shape != sw.shape or sw.shape != tw.shape:
        raise ValueError("unit_ids, student_wrong, teacher_wrong must share a shape")
    units = sorted({str(u) for u in ids})
    per_unit_delta = delta / len(units)
    out: Dict[Hashable, McNemarCertificate] = {}
    for unit in units:
        mask = np.array([str(u) == unit for u in ids])
        n = int(mask.sum())
        b = int(np.sum(mask & sw & ~tw))
        c = int(np.sum(mask & ~sw & tw))
        if n < min_n:
            lcb, ucb = -math.inf, math.inf
        else:
            lcb, ucb = mcnemar_interval(b, c, per_unit_delta, n)
        out[unit] = McNemarCertificate(unit=unit, n=n, b=b, c=c, delta=per_unit_delta, lcb=lcb, ucb=ucb)
    return out
