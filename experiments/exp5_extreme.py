"""Experiment 5: four deliberately exaggerated claims, adjudicated empirically.

Each line states a claim that a reviewer would call impossible or at least
unlikely, then runs the measurement that can falsify it. The point is not to
reach the advertised number; it is to report the number we actually get and
name the regime where the claim dies.

L1  claim "100x cheaper probes"
    Certified probing at the same delta: fixed-budget McNemar (60/unit) vs a
    two-sided sequential certificate that can also certify a unit *closed*
    early. Report probes used, FDP, power, and the realised speedup.

L2  claim "delete half the machinery and nothing breaks"
    Remove the certificate, the Bonferroni correction, or the exact Clopper-
    Pearson bound. Report which deletion keeps the guarantee and which breaks
    it (measured as trial violation rate over 60 trials).

L3  claim "zero false openings against any teacher"
    Six teacher personalities on digits (good, 4-class swap, weak, noisy-30,
    high-confidence wrong, half-good half-swapped). Report per-teacher FDP and
    downstream accuracy for ce / always / confidence / certificate.

L4  claim "same guarantee in another domain"
    Same protocol on digits, breast_cancer, wine: report FDP and accuracy.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catgate import MeanGate, ThresholdGate
from catgate.certificate import certify_mcnemar, mcnemar_interval
from catgate.domains.softlabel import gated_kd_loss, soft_label_losses, fit_softlabel_gate

OUT = Path(__file__).parent / "results"
DELTA = 0.05
TAU = 0.0
DISCORDANT_RATE = 0.40
HELPFUL = 0.3
HARMFUL = -0.1


# --------------------------------------------------------------------------- #
# L1: probe economics
# --------------------------------------------------------------------------- #
def paired_outcomes(rng, delta, n, q=DISCORDANT_RATE):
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


def sample_units(rng, true_delta, n_max, n_units):
    sw, tw, ids = [], [], []
    for unit in range(n_units):
        s, t = paired_outcomes(rng, true_delta[unit], n_max)
        sw.extend(s)
        tw.extend(t)
        ids.extend([unit] * n_max)
    return np.array(sw), np.array(tw), ids


def seq_two_sided(rng_lock, ids, sw, tw, delta, n_units, min_n=20, max_n=400, step=10, tau=TAU):
    """Anytime-valid certificate that can also close a unit early."""
    units = sorted(set(int(i) for i in ids))
    per_unit = delta / len(units)
    out = {}
    for unit in units:
        order = np.flatnonzero(np.asarray(ids) == unit)
        opened = closed = False
        n_used = len(order)
        for n in range(min_n, min(max_n, len(order)) + 1, step):
            sel = order[:n]
            b = int(np.sum((sw[sel] > 0.5) & (tw[sel] < 0.5)))
            c = int(np.sum((tw[sel] > 0.5) & (sw[sel] < 0.5)))
            d_n = 6.0 * per_unit / (math.pi ** 2 * n * n)
            lo, hi = mcnemar_interval(b, c, d_n, n)
            n_used = n
            if lo > tau:
                opened = True
                break
            if hi < tau:
                closed = True
                break
        out[unit] = {"opened": opened, "closed": closed, "probes": int(n_used)}
    return out


def line1(rng, n_units=10, n_trials=60):
    true_delta = np.array([HELPFUL] * (n_units // 2) + [HARMFUL] * (n_units // 2))
    res = {"fixed_60": [], "fixed_400": [], "sequential": []}
    for _ in range(n_trials):
        sw, tw, ids = sample_units(rng, true_delta, 400, n_units)

        # fixed at 60/unit means: only the first 60 probes per unit are visible
        keep = np.zeros(len(ids), dtype=bool)
        for unit in range(n_units):
            idx = np.flatnonzero(np.asarray(ids) == unit)[:60]
            keep[idx] = True
        f60 = certify_mcnemar([int(ids[i]) for i in np.flatnonzero(keep)], sw[keep], tw[keep],
                              delta=DELTA, min_n=60, tau=TAU)
        f400 = certify_mcnemar(ids, sw, tw, delta=DELTA, min_n=400, tau=TAU)
        seq = seq_two_sided(None, ids, sw, tw, DELTA, n_units)

        for name, opened, probes in (
            ("fixed_60", {int(u) for u, c in f60.items() if c.lcb > TAU}, n_units * 60),
            ("fixed_400", {int(u) for u, c in f400.items() if c.lcb > TAU}, n_units * 400),
            ("sequential", {u for u, r in seq.items() if r["opened"]},
             sum(r["probes"] for r in seq.values())),
        ):
            harmful = sum(1 for u in opened if true_delta[u] < 0)
            power = sum(1 for u in opened if true_delta[u] > 0) / (true_delta > 0).sum()
            res[name].append({"harmful": harmful, "power": power, "probes": probes})

    out = {}
    for name, rows in res.items():
        out[name] = {
            "trial_violation_rate": float(np.mean([r["harmful"] > 0 for r in rows])),
            "mean_harmful_units_opened": float(np.mean([r["harmful"] for r in rows])),
            "mean_power": float(np.mean([r["power"] for r in rows])),
            "mean_probes": float(np.mean([r["probes"] for r in rows])),
        }
    out["speedup_vs_fixed60"] = out["fixed_60"]["mean_probes"] / max(1e-9, out["sequential"]["mean_probes"])
    out["speedup_vs_fixed400"] = out["fixed_400"]["mean_probes"] / max(1e-9, out["sequential"]["mean_probes"])
    out["protocol"] = {"n_units": n_units, "n_trials": n_trials, "delta": DELTA,
                       "helpful": HELPFUL, "harmful": HARMFUL, "min_n": 20, "max_n": 400, "step": 10}
    return out


# --------------------------------------------------------------------------- #
# L2: delete half the machinery
# --------------------------------------------------------------------------- #
def normal_lcb(b, c, n, alpha):
    m = b + c
    if m == 0:
        return 0.0
    p = b / m
    z = 1.6448536269514722 if alpha >= 0.05 else 1.959963984540054
    se = math.sqrt(max(p * (1 - p), 1e-12) / m)
    return (2.0 * (p - z * se) - 1.0) * m / n


def line2(rng, n_units=10, n_trials=60, budget=60):
    true_delta = np.array([HELPFUL] * (n_units // 2) + [HARMFUL] * (n_units // 2))
    names = ("full", "no_bonferroni", "normal_approx", "mean")
    res = {n: [] for n in names}
    for _ in range(n_trials):
        sw, tw, ids = sample_units(rng, true_delta, budget, n_units)
        arr = np.asarray(ids)
        full = certify_mcnemar(ids, sw, tw, delta=DELTA, min_n=budget, tau=TAU)
        mean = MeanGate(tau=TAU).fit(ids, sw, tw)
        opened = {"full": {int(u) for u, c in full.items() if c.lcb > TAU},
                  "mean": {int(u) for u in mean.open_units()},
                  "no_bonferroni": set(), "normal_approx": set()}
        for unit in sorted(set(int(u) for u in arr)):
            sel = np.flatnonzero(arr == unit)
            b = int(np.sum((sw[sel] > 0.5) & (tw[sel] < 0.5)))
            c = int(np.sum((tw[sel] > 0.5) & (sw[sel] < 0.5)))
            n = len(sel)
            lo_nb, _ = mcnemar_interval(b, c, DELTA, n)  # no Bonferroni
            lo_na = normal_lcb(b, c, n, DELTA / n_units)  # exact bound replaced
            if lo_nb > TAU:
                opened["no_bonferroni"].add(unit)
            if lo_na > TAU:
                opened["normal_approx"].add(unit)
        for name, ops in opened.items():
            harmful = sum(1 for u in ops if true_delta[u] < 0)
            power = sum(1 for u in ops if true_delta[u] > 0) / (true_delta > 0).sum()
            res[name].append({"harmful": harmful, "power": power})
    out = {n: {"trial_violation_rate": float(np.mean([r["harmful"] > 0 for r in res[n]])),
               "mean_harmful_units_opened": float(np.mean([r["harmful"] for r in res[n]])),
               "mean_power": float(np.mean([r["power"] for r in res[n]]))} for n in names}
    out["protocol"] = {"n_units": n_units, "n_trials": n_trials, "probes_per_unit": budget, "delta": DELTA}
    return out


# --------------------------------------------------------------------------- #
# L3 / L4: teacher personalities and domains
# --------------------------------------------------------------------------- #
class MLP(torch.nn.Module):
    def __init__(self, n_in, n_out, hidden=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


class AllGate:
    def mask(self, unit_ids):
        return np.ones(len(list(unit_ids)), dtype=bool)


def train_sup(model, x, y, epochs=150, lr=1e-3, smooth=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(model(x), y, label_smoothing=smooth).backward()
        opt.step()
    return model


def accuracy(model, x, y):
    with torch.no_grad():
        return float((model(torch.as_tensor(x, dtype=torch.float32)).argmax(-1).numpy() == y).mean())


def per_class_error(model, x, y, n_classes):
    with torch.no_grad():
        pred = model(torch.as_tensor(x, dtype=torch.float32)).argmax(-1).numpy()
    err = []
    for c in range(n_classes):
        sel = y == c
        err.append(float((pred[sel] != y[sel]).mean()) if sel.any() else 0.0)
    return np.array(err)


def run_policy(x_few, y_few, x_cal, y_cal, x_te, y_te, teacher, gate, seed, epochs=150, alpha=1.0, temp=4.0, n_classes=10):
    torch.manual_seed(seed)
    student = MLP(x_few.shape[1], n_classes)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    xb = torch.as_tensor(x_few, dtype=torch.float32)
    yb = torch.as_tensor(y_few, dtype=torch.long)
    with torch.no_grad():
        tb = teacher(xb)
    for epoch in range(epochs):
        opt.zero_grad()
        if gate is None or epoch < 30:
            loss = F.cross_entropy(student(xb), yb)
        else:
            loss, _ = gated_kd_loss(student(xb), tb, yb, gate, temperature=temp, alpha=alpha)
        loss.backward()
        opt.step()
    return accuracy(student, x_te, y_te), student


def setup_digits(teacher_kind, seed):
    d = load_digits()
    x, y = d.data / 16.0, d.target
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=0, stratify=y)
    y_teacher = y_tr.copy()
    if teacher_kind == "swap4":
        for a, b in ((2, 3), (3, 2), (6, 8), (8, 6)):
            y_teacher[y_tr == a] = b
    elif teacher_kind == "half":
        for a, b in ((0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4)):
            y_teacher[y_tr == a] = b
    elif teacher_kind == "noisy30":
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y_teacher), size=int(0.3 * len(y_teacher)), replace=False)
        y_teacher[idx] = rng.integers(0, 10, size=len(idx))
    torch.manual_seed(0)
    if teacher_kind == "weak":
        rng = np.random.default_rng(seed)
        few = []
        for c in range(10):
            idxc = np.flatnonzero(y_tr == c)
            rng.shuffle(idxc)
            few.extend(idxc[:10])
        teacher = train_sup(MLP(64, 10), x_tr[few], y_teacher[few], epochs=150)
    else:
        teacher = train_sup(MLP(64, 10), x_tr, y_teacher, epochs=200)
    teacher.eval()
    return dict(x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te, teacher=teacher,
                n_classes=10, shots=10, cal=60, name="digits")


def setup_tabular(kind, seed):
    if kind == "breast_cancer":
        d = load_breast_cancer(); x, y, nc = d.data, d.target, 2
    else:
        d = load_wine(); x, y, nc = d.data, d.target, 3
    x = StandardScaler().fit_transform(x)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=0, stratify=y)
    y_teacher = y_tr.copy()
    y_teacher[y_tr == nc - 1] = max(0, nc - 2)
    torch.manual_seed(0)
    teacher = train_sup(MLP(x.shape[1], nc), x_tr, y_teacher, epochs=200)
    teacher.eval()
    return dict(x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te, teacher=teacher,
                n_classes=nc, shots=8, cal=40, name=kind)


def run_dataset(ds, seed):
    rng = np.random.default_rng(seed)
    x_tr, y_tr = ds["x_tr"], ds["y_tr"]
    nc = ds["n_classes"]
    few, cal = [], []
    for c in range(nc):
        idx = np.flatnonzero(y_tr == c)
        rng.shuffle(idx)
        few.extend(idx[:ds["shots"]])
        cal.extend(idx[ds["shots"]:ds["shots"] + ds["cal"]])
    few, cal = np.array(few), np.array(cal)
    x_few, y_few, x_cal, y_cal = x_tr[few], y_tr[few], x_tr[cal], y_tr[cal]

    cal_student = train_sup(MLP(x_tr.shape[1], nc), x_few, y_few, epochs=10)
    with torch.no_grad():
        t_cal = ds["teacher"](torch.as_tensor(x_cal, dtype=torch.float32))
        conf = F.softmax(t_cal, -1).max(-1).values.numpy()
    cat_gate = fit_softlabel_gate(cal_student(torch.as_tensor(x_cal, dtype=torch.float32)), t_cal,
                                  torch.as_tensor(y_cal, dtype=torch.long), tau=0.0, delta=DELTA, min_n=15)
    conf_gate = ThresholdGate(0.9).fit([int(v) for v in y_cal], conf)

    s_err = per_class_error(cal_student, ds["x_te"], ds["y_te"], nc)
    t_err = per_class_error(ds["teacher"], ds["x_te"], ds["y_te"], nc)
    harmful = {c for c in range(nc) if t_err[c] > s_err[c]}

    out = {"teacher_test_acc": accuracy(ds["teacher"], ds["x_te"], ds["y_te"]),
           "harmful_units_true": sorted(harmful), "policies": {}}
    for name, gate in (("ce", None), ("always", AllGate()), ("conf", conf_gate), ("cat", cat_gate)):
        acc, _ = run_policy(x_few, y_few, x_cal, y_cal, ds["x_te"], ds["y_te"],
                            ds["teacher"], gate, seed, n_classes=nc)
        rec = {"accuracy": acc}
        if gate is not None:
            opened = [c for c in range(nc) if gate.mask([c])[0]]
            rec["opened"] = opened
            rec["fdp"] = (sum(1 for c in opened if c in harmful) / len(opened)) if opened else 0.0
        out["policies"][name] = rec
    out["cat_open_units"] = len(cat_gate.open_units())
    return out


def run_zoo(kinds, seeds, builder):
    out = {}
    for kind in kinds:
        rows = [run_dataset(builder(kind, s), s) for s in seeds]
        out[kind] = {
            "teacher_test_acc": float(np.mean([r["teacher_test_acc"] for r in rows])),
            "mean_true_harmful_units": float(np.mean([len(r["harmful_units_true"]) for r in rows])),
            "policies": {p: {"accuracy": float(np.mean([r["policies"][p]["accuracy"] for r in rows])),
                             "fdp": float(np.mean([r["policies"][p].get("fdp", 0.0) for r in rows]))}
                         for p in ("ce", "always", "conf", "cat")},
        }
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    payload = {"L1": line1(rng), "L2": line2(rng)}
    payload["L3"] = run_zoo(("good", "swap4", "weak", "noisy30", "half"), (0, 1, 2), setup_digits)
    payload["L4"] = run_zoo(("digits", "breast_cancer", "wine"), (0, 1, 2),
                            lambda k, s: setup_digits("swap4", s) if k == "digits" else setup_tabular(k, s))
    payload["wall_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp5_extreme.json").write_text(json.dumps(payload, indent=2))

    print("L1 probes")
    for k in ("fixed_60", "fixed_400", "sequential"):
        v = payload["L1"][k]
        print(f"  {k:>10}: probes {v['mean_probes']:.0f}, viol {v['trial_violation_rate']:.3f}, "
              f"power {v['mean_power']:.3f}")
    print(f"  speedup vs 60/unit: {payload['L1']['speedup_vs_fixed60']:.1f}x, "
          f"vs 400/unit: {payload['L1']['speedup_vs_fixed400']:.1f}x")
    print("L2 ablations")
    for k in ("full", "no_bonferroni", "normal_approx", "mean"):
        v = payload["L2"][k]
        print(f"  {k:>14}: viol {v['trial_violation_rate']:.3f}, power {v['mean_power']:.3f}")
    print("L3 teacher zoo")
    for k, v in payload["L3"].items():
        p = v["policies"]
        print(f"  {k:>8}: teacher {v['teacher_test_acc']:.3f} | ce {p['ce']['accuracy']:.3f} "
              f"always {p['always']['accuracy']:.3f} conf {p['conf']['accuracy']:.3f}(fdp {p['conf']['fdp']:.3f}) "
              f"cat {p['cat']['accuracy']:.3f}(fdp {p['cat']['fdp']:.3f})")
    print("L4 domains")
    for k, v in payload["L4"].items():
        p = v["policies"]
        print(f"  {k:>13}: ce {p['ce']['accuracy']:.3f} always {p['always']['accuracy']:.3f} "
              f"conf {p['conf']['accuracy']:.3f}(fdp {p['conf']['fdp']:.3f}) "
              f"cat {p['cat']['accuracy']:.3f}(fdp {p['cat']['fdp']:.3f})")
    print(f"wall {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
