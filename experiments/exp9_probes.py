"""Experiment 9: how many probes does a unit need before the gate can say anything?

The certificate's coverage is a function of calibration probes per unit, not of
the teacher's quality. On four domains and four calibration budgets we measure
how many units can be certified open, the false-discovery proportion among them,
and what the gate costs in the zero-coverage regime (it degenerates to CE).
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
import exp8_crossdomain as C

OUT = Path(__file__).parent / "results"
BUDGETS = (20, 40, 80, 160)
SEEDS = (0, 1, 2)
DOMAINS = ("digits", "breast_cancer", "wine", "news20")


def coverage(domain, seed, per_class):
    ds = C.prep(domain, seed)
    rng = np.random.default_rng(seed)
    few, cal = [], []
    for c in range(ds["n_classes"]):
        idx = np.flatnonzero(ds["y_tr"] == c)
        rng.shuffle(idx)
        few.extend(idx[:ds["shots"]])
        cal.extend(idx[ds["shots"]:ds["shots"] + per_class])
    few, cal = np.array(few), np.array(cal)
    x_few, y_few = ds["x_tr"][few], ds["y_tr"][few]
    x_cal, y_cal = ds["x_tr"][cal], ds["y_tr"][cal]

    student = E.train_sup(E.MLP(x_few.shape[1], ds["n_classes"]), x_few, y_few, epochs=10)
    with torch.no_grad():
        t_cal = ds["teacher"](torch.as_tensor(x_cal, dtype=torch.float32))
    gate = E.fit_softlabel_gate(student(torch.as_tensor(x_cal, dtype=torch.float32)), t_cal,
                                torch.as_tensor(y_cal, dtype=torch.long), tau=0.0, delta=0.05, min_n=15)
    s_err = E.per_class_error(student, ds["x_te"], ds["y_te"], ds["n_classes"])
    t_err = E.per_class_error(ds["teacher"], ds["x_te"], ds["y_te"], ds["n_classes"])
    harmful = {c for c in range(ds["n_classes"]) if t_err[c] > s_err[c]}
    opened = [int(u) for u in gate.open_units()]
    return {"opened": opened, "fdp": (sum(1 for c in opened if c in harmful) / len(opened)) if opened else 0.0,
            "harmful": sorted(harmful)}


def main():
    t0 = time.time()
    out = {}
    for domain in DOMAINS:
        out[domain] = {}
        for budget in BUDGETS:
            rows = [coverage(domain, s, budget) for s in SEEDS]
            out[domain][str(budget)] = {
                "coverage": float(np.mean([len(r["opened"]) for r in rows])),
                "fdp": float(np.mean([r["fdp"] for r in rows])),
                "units_total": int(C.prep(domain, 0)["n_classes"]),
            }
    out["protocol"] = {"budgets": list(BUDGETS), "seeds": list(SEEDS), "delta": 0.05, "tau": 0.0,
                       "domain_unit_counts": {d: C.prep(d, 0)["n_classes"] for d in DOMAINS}}
    out["wall_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp9_probes.json").write_text(json.dumps(out, indent=2))

    print(f"{'domain':>14} " + " ".join(f"{b:>10}" for b in BUDGETS))
    for d in DOMAINS:
        print(f"{d:>14} " + " ".join(f"{out[d][str(b)]['coverage']:>10.1f}" for b in BUDGETS))
    print("wall", out["wall_seconds"], "s")


if __name__ == "__main__":
    main()
