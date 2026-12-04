"""CAT: Certified Advantage Transfer.

Only transfer teacher signal across units whose advantage lower confidence
bound is positive, with a simultaneous finite-sample guarantee over all units.
"""

from .certificate import Report, UnitCertificate, certify_units, empirical_bernstein_interval
from .gate import AdvantageGate, MeanGate, ThresholdGate
from . import domains

__all__ = [
    "AdvantageGate",
    "MeanGate",
    "ThresholdGate",
    "Report",
    "UnitCertificate",
    "certify_units",
    "empirical_bernstein_interval",
    "domains",
]

__version__ = "0.1.0"
