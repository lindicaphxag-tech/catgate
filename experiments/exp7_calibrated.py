"""Experiment 7: gate decides where, calibration decides how hard.

Certificate gate fixes the binary decision (open/closed per unit). The strength
of the transfer is then chosen on the calibration split from a small grid, so a
teacher whose soft targets are unusable does not get to shout just because its
accuracy happens to be higher on the unit.

Policies compared per teacher: ce, always (alpha max), certificate gate with
LCB-conditioned alpha, and certificate gate with calibration-selected alpha.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp5_extreme as E
import exp6_alpha as X

OUT = Path(__file__).parent / "results"
GRID = (0.25, 0.5, 1.0, 2.0)
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("good", "swap4", "weak", "noisy30", "half")


def prep(kind, seed):
    ds = E.setup_digits(kind, seed)
    rng = np.random.default_rng(seed)
    few, cal = [], []
    for c in range(ds["n_classes"]):
        idx = np.flatnonzero(ds["y_tr"] == c)
        rng.shuffle(idx)
        few.extend(idx[:ds["shots"]])
        cal.extend(idx[ds["shots"]:ds["shots"] + ds["cal"]])
    few, cal = np.array(few), np.array(cal)
    x_few, y_few = ds["x_tr"][few], ds["y_tr"][few]
    x_cal, y_cal = ds["x_tr"][cal], ds["y_tr"][cal]
    cs = E.train_sup(E.MLP(ds["x_tr"].shape[1], ds["n_classes"]), x_few, y_few, epochs=10)
    with torch.no_grad():
        t_cal = ds["teacher"](torch.as_tensor(x_cal, dtype=torch.float32))
        tb = ds["teacher"](torch.as_tensor(x_few, dtype=torch.float32))
    gate = E.fit_softlabel_gate(cs(torch.as_tensor(x_cal, dtype=torch.float32)), t_cal,
                                torch.as_tensor(y_cal, dtype=torch.long), tau=0.0, delta=0.05, min_n=15)
    return ds, x_few, y_few, x_cal, y_cal, tb, gate


def train(ds, x_few, y_few, tb, gate, alpha, seed, x_ev, y_ev):
    torch.manual_seed(seed)
    student = E.MLP(x_few.shape[1], ds["n_classes"])
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    xb = torch.as_tensor(x_few, dtype=torch.float32)
    yb = torch.as_tensor(y_few, dtype=torch.long)
    for epoch in range(150):
        opt.zero_grad()
        if gate is None or epoch < 30:
            loss = F.cross_entropy(student(xb), yb)
        elif isinstance(gate, E.AllGate):
            loss, _ = E.gated_kd_loss(student(xb), tb, yb, gate, temperature=X.TEMP, alpha=alpha)
        else:
            loss, _ = X.kd_conditioned(student(xb), tb, yb, gate, alpha_max=alpha)
        loss.backward()
        opt.step()
    return E.accuracy(student, x_ev, y_ev)


def run(kind, seed):
    ds, x_few, y_few, x_cal, y_cal, tb, gate = prep(kind, seed)
    best = None
    for alpha in GRID:
        acc_cal = train(ds, x_few, y_few, tb, gate, alpha, seed, x_cal, y_cal)
        if best is None or acc_cal > best[0]:
            best = (acc_cal, alpha)
    acc_ce = train(ds, x_few, y_few, tb, None, 0.0, seed, ds["x_te"], ds["y_te"])
    acc_always = train(ds, x_few, y_few, tb, E.AllGate(), 2.0, seed, ds["x_te"], ds["y_te"])
    acc_cal = train(ds, x_few, y_few, tb, gate, best[1], seed, ds["x_te"], ds["y_te"])
    acc_lcb = train(ds, x_few, y_few, tb, gate, 2.0, seed, ds["x_te"], ds["y_te"])
    return {"ce": acc_ce, "always": acc_always, "cat_lcb": acc_lcb,
            "cat_cal": acc_cal, "alpha_cal": best[1], "cal_acc": best[0],
            "teacher_acc": E.accuracy(ds["teacher"], ds["x_te"], ds["y_te"])}


def main():
    t0 = time.time()
    out = {}
    for kind in KINDS:
        rows = [run(kind, s) for s in SEEDS]
        out[kind] = {
            "teacher_acc": float(np.mean([r["teacher_acc"] for r in rows])),
            "alpha_cal_mean": float(np.mean([r["alpha_cal"] for r in rows])),
            "accuracy": {m: {"mean": float(np.mean([r[m] for r in rows]),
                                    ), "std": float(np.std([r[m] for r in rows]))}
                         for m in ("ce", "always", "cat_lcb", "cat_cal")},
        }
    out["protocol"] = {"alpha_grid": list(GRID), "seeds": list(SEEDS), "shots": 10,
                       "cal_per_class": 60, "epochs": 150, "delta": 0.05, "tau": 0.0}
    out["wall_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp7_calibrated.json").write_text(json.dumps(out, indent=2))

    print(f"{'teacher':>8} {'tacc':>6} {'ce':>7} {'always':>7} {'cat_lcb':>8} {'cat_cal':>8} {'alpha':>6}")
    for k, v in out.items():
        if k in ("protocol", "wall_seconds"):
            continue
        a = v["accuracy"]
        print(f"{k:>8} {v['teacher_acc']:.3f} {a['ce']['mean']:.3f} {a['always']['mean']:.3f} "
              f"{a['cat_lcb']['mean']:.3f} {a['cat_cal']['mean']:.3f} {v['alpha_cal_mean']:.2f}")
    print("wall", out["wall_seconds"], "s")


if __name__ == "__main__":
    main()
