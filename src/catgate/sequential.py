"""Anytime-valid sequential certificates.

Fixed-sample certificates spend the whole probe budget before deciding. A
sequential certificate can stop as soon as a unit is decided, which matters
when probes are expensive (teacher rollouts in OPD, human-verified samples in
small-sample vision, environment resets in embodied evaluation).

Validity under optional stopping comes from a union bound over sample sizes:
allocate ``delta_n = 6 * delta_u / (pi^2 * n^2)`` to each checkpoint ``n``.
Since ``sum_n 1/n^2 = pi^2/6``, the allocated budget sums to ``delta_u``, so

    P(exists n: Delta outside the n-th bound) <= delta_u

for any stopping rule that depends only on the past. Dividing ``delta`` over
units keeps the guarantee simultaneous across units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence

import numpy as np

from .certificate import mcnemar_interval
from .gate import AdvantageGate


@dataclass
class SequentialUnitResult:
    unit: str
    n_used: int
    b: int
    c: int
    lcb: float
    opened: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "unit": self.unit,
            "n_used": self.n_used,
            "b": self.b,
            "c": self.c,
            "lcb": self.lcb,
            "opened": self.opened,
        }


@dataclass
class SequentialGate:
    """Anytime-valid McNemar gate with per-unit early stopping."""

    delta: float = 0.05
    tau: float = 0.0
    min_n: int = 20
    max_n: int = 200
    step: int = 10
    results: Dict[str, SequentialUnitResult] = field(default_factory=dict)

    def fit(
        self,
        unit_ids: Sequence[Hashable],
        student_wrong: Sequence[float],
        teacher_wrong: Sequence[float],
    ) -> "SequentialGate":
        ids = [str(u) for u in unit_ids]
        sw = np.asarray(student_wrong, dtype=float) > 0.5
        tw = np.asarray(teacher_wrong, dtype=float) > 0.5
        if not (len(ids) == len(sw) == len(tw)):
            raise ValueError("unit_ids, student_wrong, teacher_wrong must share a length")

        units = sorted(set(ids))
        per_unit_delta = self.delta / len(units)
        self.results = {}
        for unit in units:
            order = [i for i, u in enumerate(ids) if u == unit]
            b = c = 0
            n_used = len(order)
            lcb = -math.inf
            opened = False
            checkpoints = list(range(self.min_n, min(self.max_n, len(order)) + 1, self.step))
            if not checkpoints:
                checkpoints = [len(order)]
            for step_n in checkpoints:
                mask = order[:step_n]
                b = int(sum(1 for i in mask if sw[i] and not tw[i]))
                c = int(sum(1 for i in mask if tw[i] and not sw[i]))
                delta_n = 6.0 * per_unit_delta / (math.pi ** 2 * step_n ** 2)
                if b + c == 0:
                    bound = 0.0
                else:
                    bound = mcnemar_interval(b, c, delta_n, step_n)[0]
                lcb = bound
                n_used = step_n
                if bound > self.tau:
                    opened = True
                    break
            self.results[unit] = SequentialUnitResult(
                unit=unit, n_used=n_used, b=b, c=c, lcb=lcb, opened=opened
            )
        return self

    def is_open(self, unit: Hashable) -> bool:
        result = self.results.get(str(unit))
        return bool(result is not None and result.opened)

    def mask(self, unit_ids: Sequence[Hashable]) -> np.ndarray:
        return np.array([self.is_open(u) for u in unit_ids], dtype=bool)

    @property
    def total_probes(self) -> int:
        return sum(r.n_used for r in self.results.values())

    @property
    def open_units(self) -> List[str]:
        return [u for u, r in self.results.items() if r.opened]

    def to_dict(self) -> Dict[str, object]:
        return {
            "delta": self.delta,
            "tau": self.tau,
            "total_probes": self.total_probes,
            "open_units": len(self.open_units),
            "units": [r.to_dict() for r in self.results.values()],
        }
