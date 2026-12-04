"""Experiment 6: certificate-conditioned transfer strength.

The gate in exp2/exp5 is binary: open or closed, and the KD strength alpha is a
single constant chosen on calibration. That leaves value on the table: a class
whose advantage lower bound is barely above zero should not receive the same
teacher pressure as one whose bound is far above zero.

Here alpha becomes a function of the certificate:

    alpha_u = alpha_max * clip(LCB_u, 0, 1),   closed units get 0

so the same paired evidence that decides *whether* to transfer also decides
*how hard*. Policies compared on five teacher personalities:

    ce        no distillation
    always    distill everywhere at alpha_max
    conf      confidence gate, alpha_max
    cat1      certificate gate, constant alpha_max
    catlcb    certificate gate, alpha_u = alpha_max * LCB_u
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
from catgate.domains.softlabel import soft_label_losses

OUT = Path(__file__).parent / "results"
ALPHA_MAX = 2.0
TEMP = 4.0
EPOCHS = 150
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("good", "swap4", "weak", "noisy30", "half")


def lcb_table(gate):
    return {u: c.lcb for u, c in gate.report.units.items()}


def kd_conditioned(student_logits, teacher_logits, targets, gate, alpha_max=None, temp=None):
    alpha_max = ALPHA_MAX if alpha_max is None else alpha_max
    temp = TEMP if temp is None else temp
    ce, kl = soft_label_losses(student_logits, teacher_logits, targets, temperature=temp)
    classes = [int(t) for t in targets.detach().cpu().tolist()]
    table = lcb_table(gate)
    alphas = np.array([
        alpha_max * float(min(1.0, max(0.0, table.get(str(c), -1.0))))
        for c in classes
    ], dtype=np.float32)
    a = torch.as_tensor(alphas, dtype=kl.dtype, device=kl.device)
    kd = (kl * a).sum() / kl.numel()
    return ce.mean() + kd, {"mean_alpha": float(a.mean().item())}


def train_policy(x_few, y_few, x_te, y_te, teacher, gate, mode, seed, n_classes):
    torch.manual_seed(seed)
    student = E.MLP(x_few.shape[1], n_classes)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    xb = torch.as_tensor(x_few, dtype=torch.float32)
    yb = torch.as_tensor(y_few, dtype=torch.long)
    with torch.no_grad():
        tb = teacher(xb)
    for epoch in range(EPOCHS):
        opt.zero_grad()
        if mode == "ce" or epoch < 30:
            loss = F.cross_entropy(student(xb), yb)
        elif mode == "catlcb":
            loss, _ = kd_conditioned(student(xb), tb, yb, gate)
        else:
            loss, _ = E.gated_kd_loss(student(xb), tb, yb, gate, temperature=TEMP, alpha=ALPHA_MAX)
        loss.backward()
        opt.step()
    return E.accuracy(student, x_te, y_te)


def run(kind, seed):
    ds = E.setup_digits(kind, seed)
    rng = np.random.default_rng(seed)
    few, cal = [], []
    for c in range(ds["n_classes"]):
        idx = np.flatnonzero(ds["y_tr"] == c)
        rng.shuffle(idx)
        few.extend(idx[:ds["shots"]])
        cal.extend(idx[ds["shots"]:ds["shots"] + ds["cal"]])
    few, cal = np.array(few), np.array(cal)
    x_few, y_few, x_cal, y_cal = ds["x_tr"][few], ds["y_tr"][few], ds["x_tr"][cal], ds["y_tr"][cal]

    cal_student = E.train_sup(E.MLP(ds["x_tr"].shape[1], ds["n_classes"]), x_few, y_few, epochs=10)
    with torch.no_grad():
        t_cal = ds["teacher"](torch.as_tensor(x_cal, dtype=torch.float32))
        conf = F.softmax(t_cal, -1).max(-1).values.numpy()
    cat_gate = E.fit_softlabel_gate(cal_student(torch.as_tensor(x_cal, dtype=torch.float32)), t_cal,
                                    torch.as_tensor(y_cal, dtype=torch.long), tau=0.0, delta=0.05, min_n=15)
    conf_gate = E.ThresholdGate(0.9).fit([int(v) for v in y_cal], conf)

    s_err = E.per_class_error(cal_student, ds["x_te"], ds["y_te"], ds["n_classes"])
    t_err = E.per_class_error(ds["teacher"], ds["x_te"], ds["y_te"], ds["n_classes"])
    harmful = {c for c in range(ds["n_classes"]) if t_err[c] > s_err[c]}
    opened = [int(u) for u in cat_gate.open_units()]
    fdp = (sum(1 for c in opened if c in harmful) / len(opened)) if opened else 0.0
    alphas = {int(u): round(float(min(1.0, max(0.0, c.lcb))), 3) for u, c in cat_gate.report.units.items()}

    accs = {}
    for mode, gate in (("ce", None), ("always", E.AllGate()), ("conf", conf_gate),
                       ("cat1", cat_gate), ("catlcb", cat_gate)):
        accs[mode] = train_policy(x_few, y_few, ds["x_te"], ds["y_te"], ds["teacher"],
                                  gate, mode, seed, ds["n_classes"])
    return {"acc": accs, "fdp_cat": fdp, "opened": opened,
            "alphas": {k: v for k, v in alphas.items() if k in opened},
            "teacher_acc": E.accuracy(ds["teacher"], ds["x_te"], ds["y_te"])}


def main():
    t0 = time.time()
    out = {}
    for kind in KINDS:
        rows = [run(kind, s) for s in SEEDS]
        out[kind] = {
            "teacher_acc": float(np.mean([r["teacher_acc"] for r in rows])),
            "fdp_cat": float(np.mean([r["fdp_cat"] for r in rows])),
            "mean_alpha_open": float(np.mean([np.mean(list(r["alphas"].values())) if r["alphas"] else 0.0
                                             for r in rows])),
            "accuracy": {m: {"mean": float(np.mean([r["acc"][m] for r in rows])),
                             "std": float(np.std([r["acc"][m] for r in rows]))}
                         for m in ("ce", "always", "conf", "cat1", "catlcb")},
        }
    out["protocol"] = {"alpha_max": ALPHA_MAX, "temperature": TEMP, "epochs": EPOCHS,
                       "seeds": list(SEEDS), "shots": 10, "cal_per_class": 60,
                       "delta": 0.05, "tau": 0.0}
    out["wall_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exp6_alpha.json").write_text(json.dumps(out, indent=2))

    hdr = f"{'teacher':>8} {'tacc':>6} " + " ".join(f"{m:>7}" for m in ("ce", "always", "conf", "cat1", "catlcb"))
    print(hdr)
    for k, v in out.items():
        if k in ("protocol", "wall_seconds"):
            continue
        a = v["accuracy"]
        print(f"{k:>8} {v['teacher_acc']:.3f} " + " ".join(f"{a[m]['mean']:.3f}" for m in
              ("ce", "always", "conf", "cat1", "catlcb")) + f"   fdp {v['fdp_cat']:.3f} mean_alpha {v['mean_alpha_open']:.3f}")
    print("wall", out["wall_seconds"], "s")


if __name__ == "__main__":
    main()
