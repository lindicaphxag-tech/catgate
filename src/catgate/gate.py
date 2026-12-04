"""Transfer gates built on the finite-sample certificates."""

from __future__ import annotations

from typing import Dict, Hashable, Iterable, List, Sequence

import numpy as np

from .certificate import Report, certify_units


class AdvantageGate:
    """Open transfer only where the advantage lower bound exceeds ``tau``.

    The gate is fitted on a calibration split of paired losses: for each
    sample we know what the student loss would be and what the teacher loss
    would be. After fitting, ``mask`` tells downstream distillation code which
    units may receive teacher signal.
    """

    def __init__(
        self,
        tau: float = 0.0,
        delta: float = 0.05,
        loss_bound: float = 1.0,
        min_n: int = 10,
    ) -> None:
        self.tau = float(tau)
        self.delta = float(delta)
        self.loss_bound = float(loss_bound)
        self.min_n = int(min_n)
        self._report: Report | None = None

    def fit(
        self,
        unit_ids: Sequence[Hashable],
        loss_student: Sequence[float],
        loss_teacher: Sequence[float],
    ) -> "AdvantageGate":
        student = np.asarray(loss_student, dtype=float)
        teacher = np.asarray(loss_teacher, dtype=float)
        if student.shape != teacher.shape:
            raise ValueError("loss_student and loss_teacher must have the same shape")
        units = certify_units(
            unit_ids,
            student - teacher,
            delta=self.delta,
            loss_bound=self.loss_bound,
            min_n=self.min_n,
        )
        self._report = Report(units=units, tau=self.tau, delta=self.delta)
        return self

    @property
    def fitted(self) -> bool:
        return self._report is not None

    @property
    def report(self) -> Report:
        if self._report is None:
            raise RuntimeError("gate is not fitted")
        return self._report

    def open_units(self) -> List[Hashable]:
        return self.report.open_units()

    def is_open(self, unit: Hashable) -> bool:
        cert = self.report.units.get(str(unit))
        return bool(cert is not None and cert.lcb > self.tau)

    def mask(self, unit_ids: Iterable[Hashable]) -> np.ndarray:
        return np.array([self.is_open(u) for u in unit_ids], dtype=bool)

    @property
    def open_mass(self) -> float:
        return self.report.open_mass()


class MeanGate:
    """Ablation: gate on the empirical mean advantage, no certificate.

    This is what most selective-distillation implementations do. It has no
    finite-sample guarantee, which the certificate-validity experiment
    quantifies.
    """

    def __init__(self, tau: float = 0.0) -> None:
        self.tau = float(tau)
        self.means: Dict[str, float] = {}

    def fit(self, unit_ids, loss_student, loss_teacher) -> "MeanGate":
        student = np.asarray(loss_student, dtype=float)
        teacher = np.asarray(loss_teacher, dtype=float)
        ids = [str(u) for u in unit_ids]
        self.means = {}
        for unit in sorted(set(ids)):
            mask = np.array([u == unit for u in ids])
            self.means[unit] = float(np.mean((student - teacher)[mask])) if mask.any() else float("-inf")
        return self

    def is_open(self, unit) -> bool:
        return self.means.get(str(unit), float("-inf")) > self.tau

    def mask(self, unit_ids) -> np.ndarray:
        return np.array([self.is_open(u) for u in unit_ids], dtype=bool)

    def open_units(self) -> List[str]:
        return [u for u, m in self.means.items() if m > self.tau]


class ThresholdGate:
    """Ablation: gate on the teacher's confidence instead of its advantage."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self.confidences: Dict[str, float] = {}

    def fit(self, unit_ids, teacher_confidence) -> "ThresholdGate":
        ids = [str(u) for u in unit_ids]
        conf = np.asarray(teacher_confidence, dtype=float)
        self.confidences = {}
        for unit in sorted(set(ids)):
            mask = np.array([u == unit for u in ids])
            self.confidences[unit] = float(np.mean(conf[mask])) if mask.any() else 0.0
        return self

    def is_open(self, unit) -> bool:
        return self.confidences.get(str(unit), 0.0) >= self.threshold

    def mask(self, unit_ids) -> np.ndarray:
        return np.array([self.is_open(u) for u in unit_ids], dtype=bool)
