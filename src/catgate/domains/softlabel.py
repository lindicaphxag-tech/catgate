"""Gated soft-label distillation for classification (BCI, small-sample CV, MLLM heads)."""

from __future__ import annotations

from typing import Hashable, Optional, Sequence

import numpy as np

import torch
import torch.nn.functional as F

from ..gate import AdvantageGate


def soft_label_losses(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 4.0,
) -> tuple:
    """Per-sample student CE loss and per-sample teacher-student KL.

    Both are returned per sample so the calibration set can be passed directly
    to ``AdvantageGate.fit``.
    """
    ce = F.cross_entropy(student_logits, targets, reduction="none")
    log_student = F.log_softmax(student_logits / temperature, dim=-1)
    teacher = F.softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(log_student, teacher, reduction="none").sum(dim=-1) * (temperature ** 2)
    return ce, kl


def fit_softlabel_gate(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    unit_ids: Optional[Sequence[Hashable]] = None,
    tau: float = 0.0,
    delta: float = 0.05,
    temperature: float = 4.0,
    loss_bound: float = 1.0,
    min_n: int = 10,
) -> AdvantageGate:
    """Fit a gate per class on a calibration split.

    The transfer unit defaults to the target class: the gate decides which
    classes receive teacher soft labels. Positive advantage means the teacher's
    loss is lower than the student's, which for soft labels is measured through
    the KL term used in the distillation objective.
    """
    with torch.no_grad():
        ce, kl = soft_label_losses(student_logits, teacher_logits, targets, temperature=temperature)
        student_wrong = (student_logits.argmax(dim=-1) != targets).float()
        teacher_wrong = (teacher_logits.argmax(dim=-1) != targets).float()
    if unit_ids is None:
        unit_ids = [int(t) for t in targets.detach().cpu().tolist()]
    gate = AdvantageGate(tau=tau, delta=delta, loss_bound=loss_bound, min_n=min_n)
    # Bounded 0/1 loss keeps the certificate valid: z = 1[student wrong] -
    # 1[teacher wrong] lies in [-1, 1], and z > 0 means the teacher is more
    # accurate on this sample.
    gate.fit(
        unit_ids,
        student_wrong.detach().cpu().numpy(),
        teacher_wrong.detach().cpu().numpy(),
    )
    return gate


def gated_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    gate: AdvantageGate,
    *,
    temperature: float = 4.0,
    alpha: float = 1.0,
) -> tuple:
    """Cross entropy plus KL distillation restricted to certified-open classes.

    Returns ``(loss, diagnostics)`` where diagnostics reports the fraction of
    the batch that received teacher signal.
    """
    ce, kl = soft_label_losses(student_logits, teacher_logits, targets, temperature=temperature)
    classes = [int(t) for t in targets.detach().cpu().tolist()]
    mask = torch.tensor(gate.mask(classes), dtype=torch.bool, device=student_logits.device)
    # average over the whole batch, so closing a gate scales the term down
    # instead of amplifying it on the remaining samples
    kd = (kl * mask.to(kl.dtype)).sum() / kl.numel()
    loss = ce.mean() + alpha * kd
    diagnostics = {
        "kd_fraction": float(mask.float().mean().item()),
        "kd_value": float(kd.detach().item()),
        "ce_value": float(ce.mean().detach().item()),
    }
    return loss, diagnostics
