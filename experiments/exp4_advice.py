"""Experiment 4: gated teacher advice in a contextual decision task.

Twelve contexts, four actions. The teacher recommends the optimal action in
eight contexts and a fixed suboptimal action in four. The student is an
epsilon-greedy tabular learner that can optionally follow teacher advice.

Policies compared: no advice, always follow, certified gating.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catgate.sequential import SequentialGate

OUT = Path(__file__).parent / "results"
SEEDS = (0, 1, 2, 3, 4)
N_CONTEXT = 12
N_ACTION = 4
GOOD = tuple(range(8))
BAD = (8, 9, 10, 11)
STEPS = 3000
EPSILON = 0.15
LR = 0.1


def make_problem(rng):
    optimal = rng.integers(0, N_ACTION, size=N_CONTEXT)
    advice = optimal.copy()
    for k in BAD:
        advice[k] = (optimal[k] + 1) % N_ACTION
    return optimal, advice


def calibrate(rng, optimal, advice, n_per_context=120):
    sw, tw, ids = [], [], []
    for k in range(N_CONTEXT):
        student_action = rng.integers(0, N_ACTION, size=n_per_context)
        student_right = student_action == optimal[k]
        teacher_right = advice[k] == optimal[k]
        sw.extend((~student_right).astype(float))
        tw.extend(np.full(n_per_context, 0.0 if teacher_right else 1.0))
        ids.extend([k] * n_per_context)
    return SequentialGate(delta=0.05, tau=0.0, min_n=40, max_n=120, step=20).fit(ids, sw, tw)


def run(seed, mode, optimal, advice, gate=None):
    rng = np.random.default_rng(seed)
    q = np.zeros((N_CONTEXT, N_ACTION))
    counts = np.zeros((N_CONTEXT, N_ACTION))
    regret = 0.0
    for _ in range(STEPS):
        k = rng.integers(0, N_CONTEXT)
        if rng.random() < EPSILON:
            action = int(rng.integers(0, N_ACTION))
        elif mode == "always":
            action = int(advice[k]) if rng.random() < 0.5 else int(q[k].argmax())
        elif mode == "cat":
            action = int(advice[k]) if gate.is_open(k) and rng.random() < 0.5 else int(q[k].argmax())
        else:
            action = int(q[k].argmax())
        reward = float(action == optimal[k])
        regret += 1.0 - reward
        counts[k, action] += 1
        q[k, action] += LR * (reward - q[k, action])
    return regret, float(np.mean(q.argmax(axis=1) == optimal))


def main():
    results = {m: {"regret": [], "greedy": []} for m in ("none", "always", "cat")}
    gates = []
    for seed in SEEDS:
        rng = np.random.default_rng(500 + seed)
        optimal, advice = make_problem(rng)
        gate = calibrate(rng, optimal, advice)
        gates.append([bool(gate.is_open(k)) for k in range(N_CONTEXT)])
        for mode in ("none", "always", "cat"):
            regret, greedy = run(seed, mode, optimal, advice, gate)
            results[mode]["regret"].append(regret)
            results[mode]["greedy"].append(greedy)

    summary = {
        "n_context": N_CONTEXT,
        "n_action": N_ACTION,
        "steps": STEPS,
        "seeds": list(SEEDS),
        "teacher_accuracy": len(GOOD) / N_CONTEXT,
        "results": {
            m: {
                "mean_regret": float(np.mean(v["regret"])),
                "mean_greedy_accuracy": float(np.mean(v["greedy"]))
            }
            for m, v in results.items()
        },
        "cat_gate_open_per_seed": gates,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp4_advice.json").write_text(json.dumps(summary, indent=2))
    for m, v in summary["results"].items():
        print(f"{m:>6}: regret {v['mean_regret']:.1f}, greedy {v['mean_greedy_accuracy']:.3f}")
    print("gates:", gates[0])


if __name__ == "__main__":
    main()
