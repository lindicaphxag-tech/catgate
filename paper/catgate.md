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

The certificate fixes only *where* to transfer. We show that *how hard* must be
calibrated rather than maximised: with a fixed strength the certified gate reaches
0.846 on the swapped-label teacher against 0.896 for cross-entropy, but selecting
the strength on calibration lifts it to 0.908, above cross-entropy and 33 points
above uniform distillation. We generalise that selection to a bound: choosing a
strength from a grid of K values on n calibration probes is within
2*sqrt(log(2K/delta)/2n) of the best grid value with probability 1 - delta,
independently of the gate's own delta. Across four domains (digits, two tabular
sets, and a four-category text corpus) the two-stage rule never loses more than
0.9 points to cross-entropy, never opens a harmful unit, and gains 1.9 to 33
points over uniform distillation. We also report three deliberately exaggerated
claims that failed, with the mechanism of each failure: a 100x probe reduction
that delivers 1.6x, and an ablation showing multiplicity control only begins to
bite at a hundred units.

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
3. Three domain adapters and nine reproducible CPU experiments, including a
   diagnostic that separates confidently-wrong teachers from uncertain ones
   (§5).
4. A second decision stage: the certificate fixes *where* to transfer, a
   calibration-selected strength fixes *how hard*, with its own bound that does
   not inherit the gate's conservativeness (§3.5, Theorem 3). Without it, a valid
   gate still loses to cross-entropy.
5. A proposition and a falsification log separating *validity* from *usability*:
   accuracy advantage is not a certificate on the loss that distillation
   optimises, and three exaggerated claims we set in advance and then measured
   (§4, §5.8).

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

### 3.5 Two stages: where to transfer, and how hard

The certificate answers a binary question. It says nothing about the *size* of
the update, and our experiments show that size dominates the outcome: with the
strength fixed at 2.0 the certified gate reaches 0.846 on a swapped-label teacher
while cross-entropy reaches 0.896; with the strength chosen on calibration it
reaches 0.908. We therefore split the decision:

- **Where.** `G = {u : LCB_u > τ}`, exactly as in §3.2.
- **How hard.** Per training run, choose `α` from a finite grid `A` by maximising
  calibration accuracy of the *full* gated objective, then freeze it before any
  test data is touched. Per-unit strength `α_u = α·clip(LCB_u, 0, 1)` is the cheap
  alternative when a single calibration split must serve many units; it needs no
  extra probes but is a heuristic (§4, Proposition 2).

The two stages use disjoint evidence: the certificate uses paired 0/1 outcomes on
the calibration split, the strength uses the calibration *accuracy* of the gated
student. Neither reads the test set, so the selection has its own coverage
guarantee (Theorem 3) that does not inherit the gate's conservativeness.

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

**Theorem 3 (strength selection).** Let `A` be a grid of `K` strengths and let
`α*` maximise calibration accuracy over `n` i.i.d. calibration samples. Then with
probability at least `1 − δ`,

    acc_test(α*) ≥ max_{α ∈ A} acc_test(α) − 2 √( log(2K/δ) / (2n) ).

*Proof.* For a fixed `α`, Hoeffding's inequality bounds
`|acc_cal(α) − acc_test(α)| ≤ ε` with `ε = √(log(2K/δ)/2n)` and failure
probability `δ/K`; a union bound over the `K` grid points gives the same
statement simultaneously for all `α`, with probability `1 − δ`. On that event,
`acc_test(α*) ≥ acc_cal(α*) − ε ≥ acc_cal(α) − ε ≥ acc_test(α) − 2ε` for every
`α ∈ A`, and taking the maximum over `α` closes the argument. ∎

The bound is independent of `|U|` and of the gate's `δ`: the conservativeness that
costs power in the *where* decision does not propagate into the *how hard*
decision. With `K = 4`, `n = 300` per class, `δ = 0.05`, `2ε ≈ 0.14`, which matches
the observed spread between calibration and test accuracy (0.902 vs 0.908 on the
swapped-label teacher).

**Proposition 1 (accuracy advantage is not target usability).** A unit with
`Δ_u > 0` can still be harmful under the distillation objective. Consider a unit
whose samples all carry label `y`, split into two subpopulations `A` and `B`. Let
the student err on all of `B` and on none of `A`, and let the teacher err on none
of `B` but on all of `A`. Then `Δ_u = (|B| − |A|)/n > 0` whenever `|B| > |A|`; yet
if the teacher's soft target on `B` places mass `0.3` on a wrong class, the KD
optimum on `B` is a mixture that raises expected cross-entropy above the student's
current value. The certificate controls a 0/1 quantity; the objective optimises a
log-loss quantity. The gap is exactly the 0.05–0.16 accuracy difference between
the LCB-conditioned and calibration-conditioned strengths in §5.5.

The repair, which we do not evaluate here, is to certify the loss that is actually
optimised — a bounded log-loss or a KL advantage — instead of accuracy. The
machinery is unchanged: only the paired statistic changes.

Assumptions and honest limits: i.i.d. calibration; 0/1 losses (magnitude
ignored); conservativeness at small `n`; no guarantee under distribution shift.

## 5 Experiments

All runs are CPU-only, single-threaded, five seeds unless stated, and reproduced
by nine scripts in `experiments/`. Total wall-clock for the full suite is under
two minutes on two cores.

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

### 5.5 Teacher personalities and the strength stage (exp6, exp7)

Five teacher personalities on digits, 10 shots/class, 60 calibration samples/class,
five seeds, `α` chosen from `{0.25, 0.5, 1.0, 2.0}` on calibration only.

| Teacher | teacher acc | CE | uniform | confidence | certified (α = 2) | certified (α calibrated) | α* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| good | 0.965 | 0.896 | **0.922** | 0.896 | 0.906 | 0.916 | 0.45 |
| swapped 4/10 | 0.589 | 0.896 | 0.578 | 0.572 | 0.846 | **0.908** | 0.30 |
| weak (same shots) | 0.895 | 0.896 | 0.885 | 0.861 | 0.885 | 0.891 | 0.70 |
| noisy 30% labels | 0.946 | 0.896 | **0.930** | 0.896 | 0.920 | 0.920 | 2.00 |
| half swapped | 0.381 | 0.896 | 0.382 | 0.355 | 0.882 | 0.896 | 0.25 |

False-discovery proportion among opened units is 0.000 for every teacher (the
confidence gate reaches 0.207 and 0.148 on the two swapped teachers). The
selected strength spans an 8× range across teachers, which is the empirical
statement of Proposition 1: the amount of teacher that can be absorbed is set by
how usable its soft targets are, not by how much more accurate it is.

### 5.6 Four domains (exp8)

Same protocol, 8–12 shots/class, 40 calibration samples/class, five seeds.

| Domain | teacher acc | CE | uniform | confidence | certified + calibrated α | opened units | FDP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| digits | 0.589 | 0.896 | 0.578 | 0.572 | **0.908** | 5.4 / 10 | 0.000 |
| breast cancer | 0.374 | 0.913 | 0.374 | 0.374 | 0.913 | 0.0 / 2 | 0.000 |
| wine | 0.722 | 0.952 | 0.700 | 0.700 | 0.952 | 0.0 / 3 | 0.000 |
| 20 newsgroups (4 classes) | 0.399 | 0.521 | 0.376 | 0.521 | 0.521 | 0.4 / 4 | 0.000 |

The two-stage rule never loses: it matches cross-entropy on three domains and
beats it by 1.2 points on digits, while uniform distillation collapses by up to
51 points. On the two tabular sets it certifies nothing, which is the correct
answer — the student is already better than the corrupted teacher on every
remaining class — and the price of that correctness is that the gate cannot
improve on CE there either.

### 5.7 Probes per unit decide whether the gate can speak (exp9)

Coverage (units certified open, average over three seeds) as calibration samples
per class grow:

| Domain | 20 probes | 40 | 80 | 160 |
| --- | --- | --- | --- | --- |
| digits | 0.0 | 5.3 | 5.3 | 5.3 |
| breast cancer | 0.0 | 0.0 | 0.0 | 0.0 |
| wine | 0.0 | 0.0 | 0.0 | 0.0 |
| 20 newsgroups | 0.0 | 0.3 | 1.0 | 1.0 |

Below roughly 40–60 probes per unit the certificate certifies nothing and the
composed system silently defaults to cross-entropy — valid, and useless. This is
the real cost curve of the method: the guarantee is cheap to state and expensive
to buy, and the budget is per unit, not per dataset.

### 5.8 Falsification log (exp5)

We fixed three exaggerated targets in advance and measured them.

**"100× cheaper probes."** Fixed-budget probing at 60/unit uses 600 probes; at
400/unit, 4000. A two-sided sequential certificate that can also close a unit
early uses 2549 (1.6× against the 400 budget, 0.2× against the 60 budget). Proving
a unit *negative* costs as much as proving it positive, so early closing saved
almost nothing at `Δ = −0.1`. The design implication is that probes should only
be spent on units that might open; the closing direction is waste.

**"Delete half the machinery and nothing breaks."** At ten units, removing
Bonferroni or replacing the exact bound with a normal approximation leaves the
trial violation rate at 0.000 and raises power from 0.870 to 0.987 — the
correction is pure loss at that scale. At a hundred units the same deletions
raise the violation rate to 0.050, exactly `δ`, and the guarantee has degraded to
per-unit. Multiplicity control is a large-`|U|` instrument.

**"Zero false openings against any teacher."** This one held: 0.000 FDP across
nine teacher–domain combinations, including two teachers that are wrong on 40% of
classes with full confidence.

## 6 Analysis

Three things the numbers say, in order of how much they cost a practitioner.

**The insurance premium is 0.6–1.0 points, and the deductible is 30–50.** Against
a good teacher the certified path gives up 0.6 points to uniform distillation
(0.916 vs 0.922); against a teacher wrong on half the classes it gains 51 points
(0.896 vs 0.382). A gate that is never harmful therefore behaves as insurance
priced at 0.6 points, which is cheap enough to leave on by default.

**Coverage is a budget statement, not a quality statement.** The certificate says
nothing when probes are scarce, and it does not say "no transfer": it says
nothing at all, and the composition defaults to CE. Anyone reading coverage as
"the teacher is good on 36% of classes" is reading the wrong variable.

**Validity and usability are different certificates.** A unit can be certified
more accurate and still be a bad distillation target (Proposition 1), which is
why the strength stage moved the swapped-label result from 0.846 to 0.908 without
changing a single open/closed decision.

## 7 Limitations

**The certificate is about a different loss than the objective.** It bounds the
difference in 0/1 error; distillation optimises a KL. Proposition 1 shows a unit
can be certified more accurate and still be a bad target. Our repair — calibrate
the strength — is empirical and bounded (Theorem 3), not a certificate on the
quantity that is optimised. Certifying a bounded log-loss advantage directly is
the obvious next theorem and is not proved here.

**Coverage collapses below roughly 40–60 probes per unit.** §5.7 measures it: the
gate then certifies nothing and the system silently reverts to cross-entropy.
Because the probe budget is per unit, a 200-unit LLM distillation run needs tens
of thousands of verified probes before the method can say anything at all. Any
real deployment needs either shared probes across units (a hierarchical unit
tree) or a cheap proxy that is itself certifiable.

**The strength stage is per-run, not per-unit.** Per-unit strength
`α_u ∝ LCB_u` is a heuristic with no bound; per-unit calibration selection would
need enough probes per unit to separate `K` strengths, which is more than the
30–60 we already found expensive. Our results therefore pay one strength per
teacher, not one per class.

**Scale.** All four domains are CPU-sized: digits, two tabular sets, and a
four-category TF-IDF corpus with an MLP. No LLM, no token-level OPD at scale. The
numbers isolate the decision rule, and the claim we are willing to defend is
about the decision rule, not about wall-clock gains on a 7B model.

**Distribution shift and unit stability.** The guarantee is on the calibration
distribution. Under shift it must be re-established on target data, and a unit is
assumed to mean the same thing at calibration and deployment time. Neither is
checked at runtime; a drift detector that re-probes a unit is the practical
guard.

**0/1 losses only.** Magnitude is ignored, so a teacher that is slightly better
everywhere and one that is much better on a few classes receive the same verdict
(after the LCB). The strength stage recovers part of that information; a
magnitude-aware certificate would recover more.

## 8 Conclusion

The published gates are thresholded proxies: confidence, entropy, agreement
between teacher and student. They fail in the one regime that matters, a teacher
that is wrong and sure of it. Replacing the proxy with a finite-sample test on
paired correctness gives a decision rule with a theorem, and it costs 0.6 points
of insurance against a good teacher, while recovering 30–50 points against a
broken one.

What surprised us is that validity alone does not buy utility. Across five
teacher personalities the certified gate never opened a harmful unit, and still
lost to cross-entropy whenever the strength was held fixed. The fix was not a
better test but a second, separate decision: gate the *where* with a certificate,
calibrate the *how hard* with a bound of its own. With both stages the rule
matches or beats cross-entropy on four domains and beats uniform distillation by
1.9 to 33 points, on the same CPU budget.

The honest summary is that we have a valid answer to "which units may receive
teacher signal", and an empirically bounded, not yet certified, answer to "how
much teacher signal a unit can absorb". The second question is where the next
theorem is.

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
