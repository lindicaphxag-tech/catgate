"""Experiment 3: gated on-policy distillation on a tabular contextual policy.

Eight contexts, five actions, one optimal action per context. The teacher is
optimal on five contexts and anti-optimal on three, but confident everywhere
-- the failure mode that entropy- or confidence-based gating cannot detect.

Student: tabular softmax policy trained with on-policy REINFORCE.
Three transfer policies are compared: no distillation, always distill,
certified gating (sequential McNemar certificates per context).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catgate.certificate import certify_mcnemar
from catgate.sequential import SequentialGate

OUT = Path(__file__).parent / "results"
SEEDS = (0, 1, 2, 3, 4)
N_CONTEXT = 12
N_ACTION = 8
GOOD_CONTEXTS = (0, 1, 2, 3, 4, 5, 6, 7)
BAD_CONTEXTS = (8, 9, 10, 11)
ITERATIONS = 200
BATCH = 64
LR = 0.02
ALPHA = 0.5


def make_problem(rng):
    optimal = rng.integers(0, N_ACTION, size=N_CONTEXT)
    anti = (optimal + 2) % N_ACTION
    teacher = np.full((N_CONTEXT, N_ACTION), 0.05)
    for k in range(N_CONTEXT):
        target = optimal[k] if k in GOOD_CONTEXTS else anti[k]
        teacher[k] = 0.05
        teacher[k, target] = 0.80
    teacher /= teacher.sum(axis=1, keepdims=True)
    return optimal, teacher


def softmax(theta):
    z = theta - theta.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def rollout(rng, policy, optimal):
    k = rng.integers(0, N_CONTEXT, size=BATCH)
    a = np.array([rng.choice(N_ACTION, p=policy[kk]) for kk in k])
    correct = (a == optimal[k]).astype(float)
    r = np.where(correct > 0, (rng.random(BATCH) < 0.85).astype(float), (rng.random(BATCH) < 0.15).astype(float))
    return k, a, r


def greedy_accuracy(policy, optimal):
    return float((policy.argmax(axis=1) == optimal).mean())


def train(seed, mode, teacher, optimal):
    rng = np.random.default_rng(seed)
    theta = np.zeros((N_CONTEXT, N_ACTION))
    baseline = np.zeros(N_CONTEXT)
    gate = None
    curve = []

    for it in range(ITERATIONS):
        policy = softmax(theta)
        k, a, r = rollout(rng, policy, optimal)
        onehot = np.zeros((BATCH, N_ACTION))
        onehot[np.arange(BATCH), a] = 1.0

        # REINFORCE with a per-context running baseline
        adv = r - baseline[k]
        np.add.at(baseline, k, 0.1 * (r - baseline[k]))
        grad = (onehot - policy[k]) * adv[:, None]

        if mode != "none" and it >= 50:
            mask = np.ones(N_CONTEXT, dtype=bool) if gate is None else gate_mask(gate)
            ce_target = teacher[k]
            kd_grad = (policy[k] - ce_target) * mask[k][:, None]
            grad = grad - ALPHA * kd_grad

        acc = np.zeros((N_CONTEXT, N_ACTION))
        np.add.at(acc, k, grad)
        counts = np.bincount(k, minlength=N_CONTEXT).astype(float).clip(min=1.0)
        theta += LR * acc / counts[:, None]

        if mode == "cat" and gate is None and it == 50:
            gate = calibrate(rng, softmax(theta), teacher, optimal)
        if it % 10 == 0:
            curve.append(greedy_accuracy(softmax(theta), optimal))

    return softmax(theta), gate, curve


def gate_mask(gate):
    return np.array([gate.is_open(k) for k in range(N_CONTEXT)])


def calibrate(rng, policy, teacher, optimal, n_per_context=200):
    sw, tw, ids = [], [], []
    for k in range(N_CONTEXT):
        a = np.array([rng.choice(N_ACTION, p=policy[k]) for _ in range(n_per_context)])
        student_right = a == optimal[k]
        teacher_right = teacher[k].argmax() == optimal[k]
        sw.extend((~student_right).astype(float))
        tw.extend(np.full(n_per_context, 0.0 if teacher_right else 1.0))
        ids.extend([k] * n_per_context)
    gate = SequentialGate(delta=0.05, tau=0.0, min_n=40, max_n=200, step=20).fit(ids, sw, tw)
    return gate


def main():
    results = {m: [] for m in ("none", "always", "cat")}
    curves = {m: [] for m in ("none", "always", "cat")}
    gates = []
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        optimal, teacher = make_problem(rng)
        for mode in ("none", "always", "cat"):
            policy, gate, curve = train(seed, mode, teacher, optimal)
            results[mode].append(greedy_accuracy(policy, optimal))
            curves[mode].append(curve)
            if gate is not None:
                gates.append([bool(gate.is_open(k)) for k in range(N_CONTEXT)])

    summary = {
        "n_context": N_CONTEXT,
        "n_action": N_ACTION,
        "iterations": ITERATIONS,
        "seeds": list(SEEDS),
        "teacher_accuracy": len(GOOD_CONTEXTS) / N_CONTEXT,
        "results": {
            m: {"mean_accuracy": float(np.mean(v)), "std": float(np.std(v)), "accuracy": v}
            for m, v in results.items()
        },
        "cat_gate_open_per_seed": gates,
        "mean_curve_every_10": {m: np.mean(np.array(v), axis=0).round(3).tolist() for m, v in curves.items()},
        "iterations_to_0p9": {
            m: float(np.mean([next((i * 10 for i, a in enumerate(c) if a >= 0.9), np.nan) for c in curves[m]]))
            for m in curves
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp3_opd.json").write_text(json.dumps(summary, indent=2))
    for m, v in summary["results"].items():
        print(f"{m:>6}: accuracy {v['mean_accuracy']:.3f} +- {v['std']:.3f}")


if __name__ == "__main__":
    main()
