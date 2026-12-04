"""Domain adapters: soft labels, on-policy distillation, decision advice."""

from .advice import advice_coverage, fit_advice_gate, gated_advice
from .opd import fit_context_gate, gated_kl, token_advantage
from .softlabel import fit_softlabel_gate, gated_kd_loss, soft_label_losses

__all__ = [
    "advice_coverage",
    "fit_advice_gate",
    "gated_advice",
    "fit_context_gate",
    "gated_kl",
    "token_advantage",
    "fit_softlabel_gate",
    "gated_kd_loss",
    "soft_label_losses",
]
