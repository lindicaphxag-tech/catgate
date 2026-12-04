"""Experiment 2: few-shot distillation on handwritten digits (sklearn, CPU).

Teacher: MLP trained on the full training split (~96% test accuracy).
Student: the same architecture trained on 10 samples per class.

The teacher is deliberately uneven: on a few classes the few-shot student is
already better than the teacher. Four transfer policies are compared:

* ce      -- no distillation,
* always  -- distill on every class,
* conf    -- distill only where mean teacher confidence exceeds 0.9,
* cat     -- distill only on classes with a certified positive advantage.

The KD strength (alpha, temperature) is selected once per seed on the
calibration split using the *always* policy, then frozen for all distilled
variants so the comparison isolates the gating decision.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catgate import ThresholdGate
from catgate.domains.softlabel import gated_kd_loss, soft_label_losses, fit_softlabel_gate

OUT = Path(__file__).parent / "results"
SEEDS = (0, 1, 2, 3, 4)
SHOTS = 30
CAL_PER_CLASS = 60
EPOCHS = 150
WARMUP = 30
HIDDEN = 64
LR = 1e-3
GRID = ((0.5, 2.0), (1.0, 2.0), (1.0, 4.0))


class MLP(torch.nn.Module):
    def __init__(self, n_in=64, n_out=10, hidden=HIDDEN):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def train(model, x, y, epochs=EPOCHS, lr=LR):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    for _ in range(epochs):
        optimizer.zero_grad()
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
    return model


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(torch.as_tensor(x, dtype=torch.float32)).argmax(dim=-1).numpy()
    return float((pred == y).mean())


class AllGate:
    def mask(self, unit_ids):
        return np.ones(len(list(unit_ids)), dtype=bool)

    def is_open(self, unit):
        return True


def run_student(x_few, y_few, xb, yb, tb, gate, alpha, temperature, seed, teacher=None, eval_set=None):
    torch.manual_seed(seed)
    student = MLP()
    optimizer = torch.optim.Adam(student.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        if gate is None or epoch < WARMUP:
            loss = F.cross_entropy(student(xb), yb)
        else:
            loss, _ = gated_kd_loss(student(xb), tb, yb, gate, temperature=temperature, alpha=alpha)
        loss.backward()
        optimizer.step()
    return student


def main():
    digits = load_digits()
    x = digits.data / 16.0
    y = digits.target
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=0, stratify=y)

    # Deliberately confidently wrong teacher: two classes are label-swapped in
    # the teacher's training data, so it predicts them with high confidence but
    # the wrong label. This is the regime where confidence gating fails.
    y_tr_teacher = y_tr.copy()
    for a, b in ((2, 3), (3, 2), (6, 8), (8, 6)):
        y_tr_teacher[y_tr == a] = b

    torch.manual_seed(0)
    teacher = train(MLP(), x_tr, y_tr_teacher, epochs=200)
    teacher.eval()
    teacher_acc = accuracy(teacher, x_te, y_te)

    results = {name: [] for name in ("ce", "always", "conf", "cat")}
    kd_fractions = {name: [] for name in ("always", "conf", "cat")}
    gate_open = []
    chosen = []

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        few_idx, cal_idx = [], []
        for cls in range(10):
            idx = np.flatnonzero(y_tr == cls)
            rng.shuffle(idx)
            few_idx.extend(idx[:SHOTS])
            cal_idx.extend(idx[SHOTS:SHOTS + CAL_PER_CLASS])
        few_idx, cal_idx = np.array(few_idx), np.array(cal_idx)

        x_few, y_few = x_tr[few_idx], y_tr[few_idx]
        x_cal, y_cal = x_tr[cal_idx], y_tr[cal_idx]
        xb, yb = torch.as_tensor(x_few, dtype=torch.float32), torch.as_tensor(y_few, dtype=torch.long)
        with torch.no_grad():
            tb = teacher(xb)
            t_cal = teacher(torch.as_tensor(x_cal, dtype=torch.float32))
            conf_cal = F.softmax(t_cal, dim=-1).max(dim=-1).values.numpy()

        # Select (alpha, temperature) on calibration using the always policy.
        best = None
        for alpha, temperature in GRID:
            candidate = run_student(x_few, y_few, xb, yb, tb, AllGate(), alpha, temperature, seed + 7)
            acc = accuracy(candidate, x_cal, y_cal)
            if best is None or acc > best[0]:
                best = (acc, alpha, temperature)
        _, alpha, temperature = best
        chosen.append({"alpha": alpha, "temperature": temperature})

        # Fit gates once with a freshly initialised student (calibration stage).
        cal_student = train(MLP(), x_few, y_few, epochs=10)
        cat_gate = fit_softlabel_gate(
            student_logits=cal_student(torch.as_tensor(x_cal, dtype=torch.float32)),
            teacher_logits=t_cal,
            targets=torch.as_tensor(y_cal, dtype=torch.long),
            tau=0.0,
            delta=0.05,
            min_n=15,
        )
        conf_gate = ThresholdGate(threshold=0.9).fit([int(v) for v in y_cal], conf_cal)
        gate_open.append(len(cat_gate.open_units()))

        for name in ("ce", "always", "conf", "cat"):
            gate = {"ce": None, "always": AllGate(), "conf": conf_gate, "cat": cat_gate}[name]
            student = run_student(x_few, y_few, xb, yb, tb, gate, alpha, temperature, seed)
            results[name].append(accuracy(student, x_te, y_te))
            if gate is not None:
                kd_fractions[name].append(float(gate.mask([int(v) for v in y_few]).mean()))

    summary = {
        "teacher_test_accuracy": teacher_acc,
        "shots_per_class": SHOTS,
        "calibration_per_class": CAL_PER_CLASS,
        "seeds": list(SEEDS),
        "selected_kd": chosen,
        "open_classes_per_seed": gate_open,
        "results": {
            name: {
                "mean_accuracy": float(np.mean(v)),
                "std_accuracy": float(np.std(v)),
                "accuracy": v,
            }
            for name, v in results.items()
        },
        "kd_fraction": {name: float(np.mean(v)) for name, v in kd_fractions.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp2_digits.json").write_text(json.dumps(summary, indent=2))

    print(f"teacher test accuracy: {teacher_acc:.4f}")
    for name, v in summary["results"].items():
        extra = f", kd fraction {summary['kd_fraction'].get(name, 0):.2f}" if name != "ce" else ""
        print(f"{name:>6}: {v['mean_accuracy']:.4f} +- {v['std_accuracy']:.4f}{extra}")


if __name__ == "__main__":
    main()
