# Certificates for transfer advantage

## Setup

Let `S` be the student, `T` the teacher, and let `u ∈ U` index **transfer units**
(classes, token-context buckets, decision states). On each calibration sample
`i` drawn i.i.d. from the calibration distribution `P`, we observe paired
outcomes

    ℓ_S(i), ℓ_T(i) ∈ {0, 1}

the 0/1 losses of student and teacher (wrong = 1). Define, per unit,

    b_u = #{i ∈ u : ℓ_S = 1, ℓ_T = 0}      (teacher fixes a student error)
    c_u = #{i ∈ u : ℓ_S = 0, ℓ_T = 1}      (teacher breaks a correct answer)
    m_u = b_u + c_u                        (discordant pairs)
    n_u = |u|

The unit advantage is

    Δ_u = P(ℓ_S = 1, ℓ_T = 0 | u) − P(ℓ_S = 0, ℓ_T = 1 | u)

which is positive exactly when the teacher is better than the student on that
unit, i.e. when distillation on `u` cannot hurt in expectation.

## Theorem 1 (simultaneous validity, fixed budget)

Let `δ ∈ (0,1)`. For each unit compute the exact Clopper–Pearson one-sided
lower bound `p_u^-` at level `δ/|U|` on the discordant success rate `b_u/m_u`,
and set

    LCB_u = (2 p_u^- − 1) · m_u / n_u.

Then, for calibration data drawn i.i.d. from `P`,

    P( ∀u ∈ U : Δ_u ≥ LCB_u ) ≥ 1 − δ.

**Proof.** Conditional on `m_u`, the discordant pairs are independent Bernoulli
with parameter `p_u = P(teacher right | discordant)`, and `Δ_u = (2p_u − 1) m_u/n_u`.
The Clopper–Pearson bound satisfies `P(p_u ≥ p_u^-) ≥ 1 − δ/|U|`; since
`x ↦ 2x − 1` is increasing and `m_u/n_u ≥ 0`, `Δ_u ≥ LCB_u` on the same event.
A union bound over `|U|` units gives the claim. `∎`

**Consequence.** Any gate defined as `G = {u : LCB_u > τ}`, with `τ ≥ 0`, satisfies
`P(∃u ∈ G : Δ_u ≤ τ) ≤ δ`, so with probability `1 − δ` no opened gate has
non-positive certified advantage on the calibration distribution.

## Theorem 2 (validity under optional stopping)

Suppose unit `u` is probed sequentially and the gate may stop at any sample size
`n`. Allocate `δ_n = 6 δ / (π² |U| n²)` and use `LCB_u(n)` built at level `δ_n`.
Since `Σ_n δ_n = δ/|U|`, a union bound over all `n` and all units gives

    P( ∀u, ∀n : Δ_u ≥ LCB_u(n) ) ≥ 1 − δ,

for every stopping rule adapted to the past. Early stopping therefore cannot
invalidate the guarantee; it only changes how many probes are spent.

## Proposition 1 (no harmful transfer on the calibration distribution)

If `u ∈ G` then, on the event of Theorem 1, `Δ_u > τ`. Hence the expected 0/1
loss of transferring on `G` is strictly lower than not transferring on `G` by at
least `τ · Σ_{u∈G} n_u / Σ_{u∈U} n_u`. With `τ = 0` the transfer is
non-harmful in expectation on every opened unit.

## What the theorem does and does not say

- It **does** control false discovery across all opened units jointly (family-wise,
  not merely per unit), which is what a practitioner needs when the gate decides
  many classes or buckets at once.
- It **does not** bound regret under distribution shift. If the target
  distribution differs from calibration, `Δ_u` may change sign. The remedy is
  re-calibration on target data, or the sequential gate restarted on target
  rollouts.
- It is **conservative at small `n`**: the exact binomial bound at level
  `δ/|U|` needs enough discordant pairs to separate `p_u` from `1/2`. Experiment 1
  measures this power cost (0.877 at 60 probes/unit, 1.00 at 400) instead of
  claiming it away.
- The 0/1 loss is deliberate. It keeps the certificate exact and assumption-free,
  at the price of ignoring the magnitude of a teacher's advantage. Magnitude can
  be reintroduced as a second-stage weighting once the gate is open; the gate
  itself stays a correctness test.

## Why not confidence

A confidence gate tests `H0: teacher uncertain`. The certificate tests
`H0: teacher not better on paired outcomes`. These diverge precisely when the
teacher is confidently wrong — experiment 2 constructs that case and shows
confidence gating retaining 98% of its coverage while losing 8.5 accuracy
points, whereas the certificate closes the four corrupted classes and keeps
36% coverage with no loss.

## Second stage: bounding the strength choice

The gate fixes `where`. It says nothing about `how hard`, and experiments 6-7
show the amount matters more than the decision: with `alpha` fixed at 2.0 the
certified gate reaches 0.846 against 0.896 for cross-entropy; with `alpha`
selected on calibration it reaches 0.908.

**Theorem 3 (strength selection).** Let `A` be a grid of `K` strengths and let
`alpha*` maximise calibration accuracy over `n` i.i.d. calibration samples. Then
with probability at least `1 - delta`,

    acc_test(alpha*) >= max_{alpha in A} acc_test(alpha) - 2 sqrt(log(2K/delta)/(2n)).

*Proof.* Hoeffding for a fixed `alpha` at failure probability `delta/K`, then a
union bound over the grid; on the joint event
`acc_test(alpha*) >= acc_cal(alpha*) - eps >= acc_cal(alpha) - eps >= acc_test(alpha) - 2eps`.

The bound is independent of `|U|` and of the gate's `delta`, so the
conservativeness paid in the `where` decision does not propagate into the
`how hard` decision. With `K = 4`, `n = 300`, `delta = 0.05`, `2eps = 0.14`,
matching the observed calibration-to-test spread (0.902 vs 0.908).

## How validity fails to imply usability

**Proposition 2.** A unit with `Delta_u > 0` can still be harmful for the
distillation objective. Take one unit whose samples all carry label `y`, with
subpopulations `A`, `B`. Student errs on all of `B`, none of `A`; teacher errs on
none of `B`, all of `A`, so `Delta_u = (|B| - |A|)/n > 0` when `|B| > |A|`. If the
teacher's soft target on `B` puts mass 0.3 on a wrong class, the KD optimum on
`B` is a mixture whose expected cross-entropy exceeds the student's current value.
The certificate controls a 0/1 quantity; the objective optimises a log-loss
quantity.

The repair: certify the loss that is optimised — a bounded log-loss or a KL
advantage — rather than accuracy. The machinery (paired counts, CP bound,
Bonferroni, sequential allocation) is unchanged; only the paired statistic changes.
That is the open theorem, not a footnote.
