"""Experiment 1: certificate validity, power, and probe cost at two budgets.

Ten transfer units, half with a genuinely helpful teacher (Delta = +0.3), half
harmful (Delta = -0.1). We sweep the probe budget per unit over a limited
(60) and an ample (400) regime and compare:

* fixed   -- simultaneous McNemar certificates at the full budget,
* mean    -- gate on the empirical mean advantage, no certificate.

The point of the sweep is that the certificate costs statistical power when
probes are scarce, and that sequential certificates buy that power back when
probes are plentiful.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catgate import MeanGate
from catgate.certificate import certify_mcnemar

OUT = Path(__file__).parent / "results"
DELTA = 0.05
TAU = 0.0
N_UNITS = 10
BUDGETS = (60, 400)
N_TRIALS = 60
DISCORDANT_RATE = 0.40

HELPFUL = 0.3
HARMFUL = -0.1


def paired_outcomes(rng, delta, n, q=DISCORDANT_RATE):
    """Sample (student_wrong, teacher_wrong) with paired advantage ``delta``."""
    b_prob = (q + delta) / 2
    c_prob = (q - delta) / 2
    u = rng.random(n)
    sw = np.zeros(n, dtype=bool)
    tw = np.zeros(n, dtype=bool)
    sw[u < b_prob] = True
    tw[(u >= b_prob) & (u < b_prob + c_prob)] = True
    rest = u >= (b_prob + c_prob)
    both_wrong = rng.random(n) < 0.5
    sw[rest & both_wrong] = True
    tw[rest & both_wrong] = True
    return sw.astype(float), tw.astype(float)


def sample_units(rng, true_delta, n_max):
    sw, tw, ids = [], [], []
    for unit in range(N_UNITS):
        s, t = paired_outcomes(rng, true_delta[unit], n_max)
        sw.extend(s)
        tw.extend(t)
        ids.extend([unit] * n_max)
    return np.array(sw), np.array(tw), ids


def evaluate(open_units, true_delta):
    harmful = [u for u in open_units if true_delta[int(u)] < 0]
    helpful = [u for u in open_units if true_delta[int(u)] > 0]
    return len(harmful), len(helpful) / max(1, int((true_delta > 0).sum()))


def run_budget(rng, true_delta, budget):
    records = []
    for _ in range(N_TRIALS):
        sw, tw, ids = sample_units(rng, true_delta, budget)

        fixed = certify_mcnemar(ids, sw, tw, delta=DELTA, min_n=budget, tau=TAU)
        fixed_open = {int(u) for u, c in fixed.items() if c.lcb > TAU}

        mean_gate = MeanGate(tau=TAU).fit(ids, sw, tw)

        records.append(
            {
                "fixed": evaluate(fixed_open, true_delta) + (N_UNITS * budget,),
                "mean": evaluate({int(u) for u in mean_gate.open_units()}, true_delta) + (N_UNITS * budget,),
            }
        )
    summary = {}
    for name in ("fixed", "mean"):
        summary[name] = {
            "trial_violation_rate": float(np.mean([r[name][0] > 0 for r in records])),
            "mean_harmful_units_opened": float(np.mean([r[name][0] for r in records])),
            "mean_power": float(np.mean([r[name][1] for r in records])),
            "mean_probes": float(np.mean([r[name][2] for r in records])),
        }
    summary["probes_per_unit_budget"] = budget
    return summary


def main():
    rng = np.random.default_rng(2026)
    true_delta = np.array([HELPFUL] * (N_UNITS // 2) + [HARMFUL] * (N_UNITS // 2))
    out = {"protocol": {
        "n_units": N_UNITS,
        "budgets": list(BUDGETS),
        "n_trials": N_TRIALS,
        "delta": DELTA,
        "tau": TAU,
        "helpful_delta": HELPFUL,
        "harmful_delta": HARMFUL,
        "discordant_rate": DISCORDANT_RATE,
    }}
    for budget in BUDGETS:
        summary = run_budget(rng, true_delta, budget)
        out[str(budget)] = summary
        print(f"budget {budget:>3}/unit")
        for name in ("fixed", "mean"):
            s = summary[name]
            print(
                f"  {name:>5}: violation {s['trial_violation_rate']:.3f}, "
                f"harmful {s['mean_harmful_units_opened']:.2f}, "
                f"power {s['mean_power']:.3f}, probes {s['mean_probes']:.0f}"
            )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp1_certificate.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
