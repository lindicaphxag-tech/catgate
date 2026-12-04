"""Experiment 8: the two-stage rule across modalities.

Stage 1 (where): certificate on paired correctness decides which units may
receive teacher signal.
Stage 2 (how much): the KD strength is selected on the calibration split from a
small grid and frozen before touching test data.

Four domains: handwritten digits, tabular binary (breast cancer), tabular
multiclass (wine), and text (20 newsgroups, four categories, TF-IDF). In each
domain the teacher is systematically wrong on a subset of classes, so a
confidence gate has no way to see it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import fetch_20newsgroups, load_breast_cancer, load_digits, load_wine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp5_extreme as E
import exp6_alpha as X

OUT = Path(__file__).parent / "results"
GRID = (0.25, 0.5, 1.0, 2.0)
SEEDS = (0, 1, 2, 3, 4)
DOMAINS = ("digits", "breast_cancer", "wine", "news20")
SHOTS = {"digits": 10, "breast_cancer": 8, "wine": 8, "news20": 12}
CAL = {"digits": 60, "breast_cancer": 40, "wine": 40, "news20": 40}


def _split(x, y, seed):
    return train_test_split(x, y, test_size=0.3, random_state=0, stratify=y)


def prep(domain, seed):
    if domain == "digits":
        d = load_digits()
        x, y, nc = d.data / 16.0, d.target, 10
        corrupt = {2: 3, 3: 2, 6: 8, 8: 6}
    elif domain == "breast_cancer":
        d = load_breast_cancer()
        x, y, nc = StandardScaler().fit_transform(d.data), d.target, 2
        corrupt = {1: 0}
    elif domain == "wine":
        d = load_wine()
        x, y, nc = StandardScaler().fit_transform(d.data), d.target, 3
        corrupt = {2: 1}
    elif domain == "news20":
        cats = ["alt.atheism", "comp.graphics", "rec.autos", "sci.med"]
        train = fetch_20newsgroups(subset="train", categories=cats,
                                   remove=("headers", "footers", "quotes"))
        vec = TfidfVectorizer(max_features=192, stop_words="english")
        x = vec.fit_transform(train.data).toarray()
        y, nc = np.asarray(train.target), 4
        corrupt = {2: 3, 3: 2}
    else:
        raise ValueError(domain)

    x_tr, x_te, y_tr, y_te = _split(x, y, seed)
    y_teacher = y_tr.copy()
    for a, b in corrupt.items():
        y_teacher[y_tr == a] = b
    torch.manual_seed(0)
    epochs = 200 if domain != "news20" else 120
    teacher = E.train_sup(E.MLP(x_tr.shape[1], nc, hidden=96 if domain == "news20" else 64),
                          x_tr, y_teacher, epochs=epochs)
    teacher.eval()
    return dict(x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te, teacher=teacher,
                n_classes=nc, shots=SHOTS[domain], cal=CAL[domain], name=domain, corrupt=corrupt)


def train_policy(ds, x_few, y_few, tb, gate, alpha, seed, x_ev, y_ev, epochs=150):
    torch.manual_seed(seed)
    student = E.MLP(x_few.shape[1], ds["n_classes"], hidden=96 if ds["name"] == "news20" else 64)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    xb = torch.as_tensor(x_few, dtype=torch.float32)
    yb = torch.as_tensor(y_few, dtype=torch.long)
    for epoch in range(epochs):
        opt.zero_grad()
        if gate is None or epoch < 30:
            loss = F.cross_entropy(student(xb), yb)
        elif getattr(gate, "report", None) is None:
            loss, _ = E.gated_kd_loss(student(xb), tb, yb, gate, temperature=X.TEMP, alpha=alpha)
        else:
            loss, _ = X.kd_conditioned(student(xb), tb, yb, gate, alpha_max=alpha)
        loss.backward()
        opt.step()
    return E.accuracy(student, x_ev, y_ev)


def run(domain, seed):
    ds = prep(domain, seed)
    rng = np.random.default_rng(seed)
    few, cal = [], []
    for c in range(ds["n_classes"]):
        idx = np.flatnonzero(ds["y_tr"] == c)
        rng.shuffle(idx)
        few.extend(idx[:ds["shots"]])
        cal.extend(idx[ds["shots"]:ds["shots"] + ds["cal"]])
    few, cal = np.array(few), np.array(cal)
    x_few, y_few, x_cal, y_cal = ds["x_tr"][few], ds["y_tr"][few], ds["x_tr"][cal], ds["y_tr"][cal]

    cal_student = E.train_sup(E.MLP(x_few.shape[1], ds["n_classes"]), x_few, y_few, epochs=10)
    with torch.no_grad():
        t_cal = ds["teacher"](torch.as_tensor(x_cal, dtype=torch.float32))
        tb = ds["teacher"](torch.as_tensor(x_few, dtype=torch.float32))
        conf = F.softmax(t_cal, -1).max(-1).values.numpy()
    gate = E.fit_softlabel_gate(cal_student(torch.as_tensor(x_cal, dtype=torch.float32)), t_cal,
                                torch.as_tensor(y_cal, dtype=torch.long), tau=0.0, delta=0.05, min_n=15)
    conf_gate = E.ThresholdGate(0.9).fit([int(v) for v in y_cal], conf)

    s_err = E.per_class_error(cal_student, ds["x_te"], ds["y_te"], ds["n_classes"])
    t_err = E.per_class_error(ds["teacher"], ds["x_te"], ds["y_te"], ds["n_classes"])
    harmful = {c for c in range(ds["n_classes"]) if t_err[c] > s_err[c]}
    opened = [int(u) for u in gate.open_units()]
    fdp = (sum(1 for c in opened if c in harmful) / len(opened)) if opened else 0.0

    best = None
    for alpha in GRID:
        acc_cal = train_policy(ds, x_few, y_few, tb, gate, alpha, seed, x_cal, y_cal)
        if best is None or acc_cal > best[0]:
            best = (acc_cal, alpha)

    out = {"teacher_acc": E.accuracy(ds["teacher"], ds["x_te"], ds["y_te"]),
           "harmful_units": sorted(harmful), "opened": opened, "fdp": fdp,
           "alpha_cal": best[1], "cal_acc": best[0]}
    out["ce"] = train_policy(ds, x_few, y_few, tb, None, 0.0, seed, ds["x_te"], ds["y_te"])
    out["always"] = train_policy(ds, x_few, y_few, tb, E.AllGate(), 2.0, seed, ds["x_te"], ds["y_te"])
    out["conf"] = train_policy(ds, x_few, y_few, tb, conf_gate, 2.0, seed, ds["x_te"], ds["y_te"])
    out["cat_lcb"] = train_policy(ds, x_few, y_few, tb, gate, 2.0, seed, ds["x_te"], ds["y_te"])
    out["cat_cal"] = train_policy(ds, x_few, y_few, tb, gate, best[1], seed, ds["x_te"], ds["y_te"])
    return out


def main():
    t0 = time.time()
    out = {}
    for domain in DOMAINS:
        rows = [run(domain, s) for s in SEEDS]
        out[domain] = {
            "teacher_acc": float(np.mean([r["teacher_acc"] for r in rows])),
            "fdp": float(np.mean([r["fdp"] for r in rows])),
            "opened_mean": float(np.mean([len(r["opened"]) for r in rows])),
            "alpha_cal": float(np.mean([r["alpha_cal"] for r in rows])),
            "cal_acc": float(np.mean([r["cal_acc"] for r in rows])),
            "accuracy": {m: {"mean": float(np.mean([r[m] for r in rows])),
                             "std": float(np.std([r[m] for r in rows]))}
                         for m in ("ce", "always", "conf", "cat_lcb", "cat_cal")},
        }
    out["protocol"] = {"alpha_grid": list(GRID), "seeds": list(SEEDS), "shots": SHOTS,
                       "cal_per_class": CAL, "epochs": 150, "delta": 0.05, "tau": 0.0}
    out["wall_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp8_crossdomain.json").write_text(json.dumps(out, indent=2))

    print(f"{'domain':>14} {'tacc':>6} {'fdp':>5} {'op':>3} {'a*':>5} "
          f"{'ce':>6} {'always':>6} {'conf':>6} {'lcb':>6} {'cal':>6}")
    for k, v in out.items():
        if k in ("protocol", "wall_seconds"):
            continue
        a = v["accuracy"]
        print(f"{k:>14} {v['teacher_acc']:.3f} {v['fdp']:.3f} {v['opened_mean']:.1f} "
              f"{v['alpha_cal']:.2f} " + " ".join(f"{a[m]['mean']:.3f}" for m in
              ("ce", "always", "conf", "cat_lcb", "cat_cal")))
    print("wall", out["wall_seconds"], "s")


if __name__ == "__main__":
    main()
