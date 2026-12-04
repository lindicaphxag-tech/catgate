# catgate — Certified Advantage Transfer

Most selective-distillation gates in 2026 decide *whether to trust the teacher*
with a heuristic: teacher confidence, entropy, teacher–student agreement, or
overlap between distributions. Those signals measure *uncertainty*, not
*correctness*. A confidently wrong teacher passes every one of them, and in
small-sample regimes that is exactly the failure mode that costs accuracy.

`catgate` replaces the heuristic with a **finite-sample certificate**. For each
transfer unit (a class, a token-context bucket, a decision state) we test the
paired null hypothesis "the teacher is no better than the student" with an exact
McNemar bound, correct for multiplicity across units, and open the gate only
when the advantage lower bound is positive. Under i.i.d. calibration data,

> with probability at least `1 - delta`, **every** open gate has a strictly
> positive teacher advantage on the calibration distribution.

The gate is available as a fixed-sample certificate and as an anytime-valid
sequential certificate that can stop probing early.

## Results (CPU-only, fully reproducible in this repo)

| Experiment | Setting | Baseline | Result |
| --- | --- | --- | --- |
| `exp1` certificate validity | 10 units, 60 probes/unit | mean-advantage gate | false-discovery **31.7% → 0.0%**, power 0.877 |
| `exp1` ample budget | 400 probes/unit | — | certified gate power 1.00, 0 violations |
| `exp2` few-shot digits | 30 shots/class, teacher confidently wrong on 4/10 classes | always-distill 0.850, confidence-gate 0.853 | **CAT 0.935** vs CE 0.938 |
| `exp3` on-policy distillation | 12 contexts, teacher wrong on 4 | always 0.667, no-distill 1.000 | **CAT 1.000**, gate opens exactly the 8 good contexts |
| `exp4` embodied advice | 12 decision contexts, teacher wrong on 4 | always regret 810, no-advice 619 | **CAT regret 427** (−31% vs no advice) |
| `exp5` falsification log | 3 exaggerated claims, 4 lines | — | 100× probe claim → **1.6×** measured; multiplicity control only bites at |U| = 100 |
| `exp6` strength stage | LCB-conditioned α, 5 teacher personalities | α fixed at 2.0 → 0.846 | **0.846 → 0.908** when α is calibrated |
| `exp7` calibrated strength | α from {0.25,0.5,1,2} on calibration | CE 0.896, always 0.578 (swapped teacher) | **0.908**, zero harmful openings |
| `exp8` four domains | digits, breast cancer, wine, 20NG text | uniform distill collapses up to 51 pts | **matches or beats CE on all four**, FDP 0.000 |
| `exp9` probe budget | coverage vs calibration probes per unit | — | below ~40–60 probes/unit the gate certifies **nothing** |

Two stages, one rule: the certificate decides *where* to transfer (`LCB > 0`),
and a calibration-selected strength decides *how hard* (`alpha` from a grid, frozen
before test). The second stage carries its own bound —
`2 sqrt(log(2K/delta)/2n)` — so the gate's conservativeness does not propagate
into the strength decision. See `paper/catgate.md` §3.5 and Theorem 3.

The confidence gate fails in `exp2` because the teacher is *confident and wrong*;
the certificate does not, because it measures paired correctness instead.

## Install

```bash
pip install -e .          # numpy only
pip install -e ".[dev]"   # + pytest, scipy, torch for the experiments
```

## Use

```python
import numpy as np
from catgate import AdvantageGate

# paired calibration outcomes: student wrong / teacher wrong
student_wrong = np.array([...])
teacher_wrong = np.array([...])
unit_ids      = np.array([...])      # class id, bucket id, state id
z = student_wrong.astype(float) - teacher_wrong.astype(float)

gate = AdvantageGate(delta=0.05, tau=0.0, min_n=20).fit(unit_ids, student_wrong, teacher_wrong)
loss, diag = gated_kd_loss(student_logits, teacher_logits, targets, gate)
```

Sequential version, with early stopping and the same guarantee:

```python
from catgate.sequential import SequentialGate
gate = SequentialGate(delta=0.05, min_n=20, max_n=600, step=20).fit(unit_ids, student_wrong, teacher_wrong)
gate.total_probes   # probes actually spent
```

Domain adapters live in `catgate.domains`: `softlabel` (classification),
`opd` (token-level on-policy distillation), `advice` (decision agents).

## Reproduce

```bash
python experiments/exp1_certificate.py   # ~6 s
python experiments/exp2_digits.py        # ~12 s
python experiments/exp3_opd.py           # ~5 s
python experiments/exp4_advice.py        # ~5 s
python experiments/exp5_extreme.py       # ~23 s (falsification log)
python experiments/exp6_alpha.py         # ~24 s (LCB-conditioned strength)
python experiments/exp7_calibrated.py    # ~33 s (calibration-selected strength)
python experiments/exp8_crossdomain.py   # ~32 s (four domains)
python experiments/exp9_probes.py        # ~40 s (coverage vs probes)
python -m pytest tests -q
```

All experiments are single-threaded and finish in under two minutes on two CPU
cores. Results land in `experiments/results/*.json`.

## What this is not

The certificate is a statement about the *calibration distribution*. Under
distribution shift the guarantee degrades, and the honest remedy is to
re-calibrate on target data (the sequential gate is built for exactly that).
The bound is conservative at small probe counts: `exp1` shows the power cost
explicitly rather than hiding it, and `exp9` shows that below roughly 40–60
probes per unit the gate certifies nothing at all and the system silently
defaults to cross-entropy.

## Files

- `docs/theory.md` — definitions, theorems (validity, optional stopping, strength selection), proofs, assumptions.
- `paper/catgate.md` — manuscript draft positioning against the 2026 gating line of work.
- `experiments/` — nine runs, each writing a JSON result file.

MIT licensed.
