# Certified Advantage Transfer: gating distillation by paired correctness, not confidence

*Draft — Zhibo Zhang, Hangzhou Dianzi University*

## Abstract

Selective distillation gates determine which samples, tokens, or prompts receive
teacher supervision. The 2026 line of work gates on teacher confidence, entropy,
distributional overlap, or teacher–student likelihood agreement. All of these
measure uncertainty or agreement, not whether the teacher is *right*; a
confidently wrong teacher passes every gate. We replace the heuristic with a
finite-sample certificate on paired correctness. For each transfer unit we test
the paired null "teacher not better than student" with an exact McNemar bound,
corrected for multiplicity over units, and open the gate only when the advantage
lower bound is positive. The resulting guarantee is simultaneous and exact:
with probability `1 − δ`, every opened unit has a strictly positive advantage on
the calibration distribution. An anytime-valid variant permits early stopping
without weakening the guarantee. We instantiate the gate in three settings
(few-shot classification, token-level on-policy distillation, and decision-agent
advice transfer). On a deliberately manipulated few-shot digits task where the
teacher is confidently wrong on four classes, uniform distillation loses 8.5
points and confidence gating loses 8.5, while certified gating loses 0.3 with
36% probe coverage; in an on-policy tabular task, uniform distillation collapses
final accuracy from 1.00 to 0.67 while certified gating stays at 1.00 and opens
exactly the eight reliable contexts; in a decision task, certified advice cuts
regret by 31% relative to no advice while uniform advice increases it by 31%.

## 1 Introduction

On-policy distillation (OPD) supplies dense token-level supervision from a
teacher on the student's own rollouts. The assumption behind it — that the
teacher's distribution is a reliable target on the states the student visits —
fails routinely, because those states are off-policy for the teacher. The 2026
response has been to *gate* the supervision: TGOPD verifies teacher reliability at
the prompt level with verifier probes [1]; O²PD restricts alignment to a reliable
prefix and to the overlap of supports [2]; cOPD contrasts strong and weak
teachers to pick favourable tokens [3]; SD-OPD keeps a signed student–base signal
only when it agrees with teacher–student feedback [4]; CaRE-KD switches
divergence geometry and rejects batches where the teacher is more uncertain than
the student [5]; GateKD gates soft targets and hidden states by predictive
entropy [6]; VISTA adapts the teacher toward verified student rollouts [7].

These mechanisms are effective, but their gating variable is *proxy* uncertainty.
Three failure modes follow. (i) A teacher can be confidently wrong: entropy and
confidence are near-optimal precisely when the teacher is mistaken. (ii) The gates
are thresholded without a statistical guarantee, so the false-discovery rate over
many classes or buckets is uncontrolled — [8] estimates that about half of
training samples harm the student under standard KD in a low-resource
summarization setting, and a threshold tuned on a validation split does not
certify that this has been fixed. (iii) Gating decisions are made per sample,
while the object a practitioner cares about is the *family* of decisions: "none of
the classes I distilled from were harmful."

This paper takes the gating variable to be **paired correctness** — whether the
teacher's answer is right where the student's is wrong — and the gating statistic
to be a **finite-sample certificate**. The contribution is a decision rule with a
proof, not a new loss: it can be dropped into any distillation objective, and it
subsumes confidence gating as an ablation that fails under confidently wrong
teachers.

Contributions:

1. A paired-outcome certificate for transfer advantage, exact at finite samples,
   with family-wise error control over units (§3, Theorem 1).
2. An anytime-valid extension: probing can stop as soon as a unit is decided,
   without invalidating the guarantee (§3, Theorem 2).
3. Three domain adapters and four reproducible CPU experiments, including a
   diagnostic that separates confidently-wrong teachers from uncertain ones
   (§5).

## 2 Related work

**Selective distillation.** TGOPD [1], O²PD [2], cOPD [3], SD-OPD [4], VISTA [7],
CaRE-KD [5], GateKD [6] all gate supervision by a proxy. Confidence gating is
the closest relative: CaRE-KD's Revival suppresses updates when the teacher is
more uncertain than the student; GateKD uses predictive entropy. Our ablation
`conf` reproduces that rule and shows it retains 98% coverage on a teacher that is
confidently wrong.

**Harm-aware distillation.** CHAD [8] estimates per-sample KD harm via gradient
alignment with the validation loss and trains a lightweight gate to generalize
the judgment. That is a learned proxy for harm; ours is an exact test on paired
correctness with an explicit error budget. The two are complementary: CHAD
targets dense per-sample decisions in text generation, the certificate targets a
small number of units where a statistical guarantee is affordable.

**Statistically certified model selection.** McNemar's test is standard for
comparing two classifiers on the same test set; Clopper–Pearson intervals are
standard for binomial proportions. We combine them with a Bonferroni split over
units and a time-uniform allocation for optional stopping, which to our knowledge
has not been used as the gating criterion in distillation.

## 3 Method

### 3.1 Units and paired outcomes

A **transfer unit** `u` is the granularity at which transfer is switched on or off:
a class in few-shot classification, a context bucket in OPD, a decision state in
advice transfer. On a calibration split we record paired 0/1 losses
`ℓ_S(i), ℓ_T(i)`, and per unit the discordant counts `b_u` (teacher right, student
wrong) and `c_u` (teacher wrong, student right).

The unit advantage `Δ_u = P(b) − P(c)` is positive exactly when transfer on `u`
is beneficial in expectation.

### 3.2 The certificate

For each unit, the exact Clopper–Pearson lower bound `p_u^-` at level `δ/|U|` on
`b_u/m_u` yields

    LCB_u = (2 p_u^- − 1) · m_u / n_u,

and the gate is `G = {u : LCB_u > τ}`. `τ ≥ 0` is the minimum advantage the
practitioner is willing to certify; `τ = 0` certifies non-harmfulness.

### 3.3 Sequential probing

With `δ_n = 6δ/(π²|U|n²)` and `LCB_u(n)` at level `δ_n`, the bound holds
simultaneously over all `n` and `u` (Theorem 2), so a unit can stop being probed
as soon as `LCB_u(n) > τ`. Probes are the expensive resource in all three of our
domains (teacher rollouts in OPD, verified samples in small-sample vision,
environment resets in embodied evaluation).

### 3.4 Adapters

- **Soft labels** (`catgate.domains.softlabel`): unit = target class; the KD term
  is averaged over the *whole* batch, so closing a gate scales the term down
  instead of amplifying it on the remaining samples. This normalization detail
  matters: averaging over the gated subset alone reintroduces the harmful
  gradient through a larger per-sample weight.
- **On-policy distillation** (`catgate.domains.opd`): unit = context bucket;
  calibration rollouts provide paired outcomes on sampled tokens.
- **Advice transfer** (`catgate.domains.advice`): unit = state or task bucket;
  paired rollout rewards.

## 4 Theory

**Theorem 1 (simultaneous validity).** Under i.i.d. calibration data,
`P(∀u : Δ_u ≥ LCB_u) ≥ 1 − δ`.

*Proof.* Condition on `m_u`; the discordant pairs are independent Bernoulli with
`p_u`, and `Δ_u = (2p_u − 1)m_u/n_u`. Clopper–Pearson gives
`P(p_u ≥ p_u^-) ≥ 1 − δ/|U|`; monotonicity of `x ↦ 2x − 1` and `m_u/n_u ≥ 0`
transfers the event to `Δ_u`, and a union bound over `|U|` units completes the
argument. ∎

**Theorem 2 (optional stopping).** With `δ_n = 6δ/(π²|U|n²)`, the bound holds
uniformly over `n` and `u` with probability `1 − δ`, for any stopping rule adapted
to the past.

*Proof.* `Σ_n 6/(π²n²) = 1`; apply Theorem 1 at each `n` with `δ_n|U|` and union
bound over `n`. ∎

**Corollary.** On the event of Theorem 1, no opened unit has advantage at most
`τ`; setting `τ = 0` certifies that every distillation decision is non-harmful in
expectation on the calibration distribution.

Assumptions and honest limits: i.i.d. calibration; 0/1 losses (magnitude
ignored); conservativeness at small `n`; no guarantee under distribution shift.

## 5 Experiments

All runs are CPU-only, single-threaded, five seeds unless stated, and reproduced
by four scripts in `experiments/`.

### 5.1 Certificate validity and power (exp1)

Ten units, five with `Δ = +0.3` and five with `Δ = −0.1`, 60 trials, `δ = 0.05`.

| Budget | Gate | Trial false-discovery | Power |
| --- | --- | --- | --- |
| 60/unit | certified | **0.000** | 0.877 |
| 60/unit | mean advantage | 0.317 | 1.000 |
| 400/unit | certified | 0.000 | 1.000 |
| 400/unit | mean advantage | 0.000 | 1.000 |

At the limited budget the mean gate opens harmful units in 31.7% of runs; the
certificate never does, at a 12% power cost that disappears once probes are ample.
This is the trade-off we claim, stated rather than hidden.

### 5.2 Few-shot classification with a confidently wrong teacher (exp2)

Digits, 30 shots/class, MLP student. The teacher is trained with four of ten
classes label-swapped, so it is confident and wrong on 40% of classes. KD strength
is selected once per seed on calibration with the always-distill policy, then
frozen for all gated variants.

| Policy | Test accuracy | Coverage |
| --- | --- | --- |
| CE only | 0.938 ± 0.006 | — |
| always distill | 0.850 ± 0.028 | 1.00 |
| confidence gate (0.9) | 0.853 ± 0.022 | 0.98 |
| **certified gate** | **0.935 ± 0.008** | 0.36 |

Confidence gating cannot see the corruption: it keeps 98% coverage and loses 8.5
points. The certificate closes the four corrupted classes and loses 0.3 points
relative to CE, i.e. it removes the harm without removing the useful signal.

### 5.3 On-policy distillation (exp3)

Twelve contexts, eight actions, teacher optimal on eight contexts and
anti-optimal on four, tabular REINFORCE student with a running baseline.

| Policy | Final greedy accuracy | Gate |
| --- | --- | --- |
| no distillation | 1.000 | — |
| always distill | 0.667 | all 12 |
| **certified gate** | **1.000** | 8 open / 4 closed |

Uniform OPD collapses to the teacher's 8/12 accuracy; the certificate opens
exactly the reliable contexts and preserves the student.

### 5.4 Decision-agent advice (exp4)

Twelve contexts, four actions, teacher advises the optimal action in eight and a
fixed suboptimal action in four; epsilon-greedy tabular learner, 3000 steps.

| Policy | Regret |
| --- | --- |
| no advice | 619.4 |
| always advise | 809.6 |
| **certified advice** | **427.2** |

Certified advice improves on no advice by 31% and on uniform advice by 47%.

## 6 Limitations

The guarantee is about the calibration distribution; under shift it must be
re-established on target data. The certificate is conservative when probes are
scarce, and it ignores advantage magnitude. Units are assumed stable — a class or
context must mean the same thing across calibration and deployment. Finally, our
experiments are small by design: they isolate the gating decision on CPU, and a
real-scale OPD evaluation on LLMs is the necessary next step, not something these
toy settings can substitute for.

## 7 Conclusion

Gating distillation by confidence is a bet that uncertainty predicts
unreliability. It does not: teachers are unreliable exactly when they are
confident. Pairing the gate with an exact test on paired correctness, and paying
for family-wise error control explicitly, gives a decision rule that can be
stated as a theorem and dropped into existing distillation code without changing
the objective.

## References

[1] Verify Before You Distill: Prompt-Level Teacher Gating for On-Policy
Distillation. arXiv:2609.02998, 2026.

[2] O²PD: Overlap-Gated On-Policy Distillation on Reliable Prefix.
arXiv:2611.07731, 2026.

[3] Contrastive On-Policy Distillation via Dual-Branch Supervision.
arXiv:2611.28359, 2026.

[4] Reinforcing What the Student Has Learned: Teacher-Guided On-Policy
Distillation. arXiv:2611.07722, 2026.

[5] Distilling What Matters: Confidence-Aware Selective Distillation for Large
Language Models. arXiv:2609.36734, 2026.

[6] GateKD: Confidence-Gated Closed-Loop Distillation for Robust Reasoning.
arXiv:2605.13136, 2026.

[7] VISTA: Verifier-Informed Student-to-Teacher Adaptation for On-Policy
Self-Distillation. arXiv:2608.28306, 2026.

[8] When Does Knowledge Distillation Hurt? Reliability-Aware Distillation for
Low-Resource Language Summarization. ACL Anthology, 2026.

[9] Maurer and Pontil. Empirical Bernstein bounds and sample variance
penalization. COLT, 2009.

[10] McNemar. Note on the sampling error of the difference between correlated
proportions or percentages. Psychometrika, 1947.
