"""Nested calibration of direct trade vs two deaths and conditional reply.
Only training labels enter calibration. Inner held series supply predictions."""

import numpy as np
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load
from crocoiteeuclasemicamark16 import FILE as MARK
from crocoiteeuclasenacrenet16 import FILE as NET
from crocoiteeuclasenacrenet16 import OUT, SPLITS
from scipy.special import expit, logit

FILE = OUT / "crocoiteeuclasenacrecal-local.npz"
MODES = ("raw", "gate", "shift", "platt", "count", "choice", "factor", "joint", "timing", "direct", "offset")


def log(p):
    return logit(p.clip(1e-7, 1 - 1e-7))


def model(p, y, tr, te, extra=None, ridge=60, slope=True, weight=None, direct=False):
    offset = log(p)
    x = np.ones((len(p), 1))
    if slope:
        x = np.c_[x, offset]
    penalty = [0.01] + ([0.1] if slope else [])
    if extra is not None:
        sd = extra[tr].std(0).clip(min=0.03)
        x = np.c_[x, ((extra - extra[tr].mean(0)) / sd).clip(-6, 6)]
        penalty += [ridge] * extra.shape[1]
    if direct:
        offset = np.zeros_like(offset)
    reg = np.diag(penalty)
    a = x[tr]
    h = offset[tr]
    w = 1 if weight is None else weight[tr]
    beta = np.zeros(x.shape[1])
    for _ in range(24):
        q = expit(h + a @ beta)
        g = a.T @ (w * (y[tr] - q)) - reg @ beta
        step = np.linalg.solve(a.T @ ((w * q * (1 - q))[:, None] * a) + reg, g)
        beta += step / max(1, np.abs(step).max() / 2)
        if np.max(np.abs(step)) < 1e-8:
            break
    return expit(offset[te] + x[te] @ beta)


def folds(b, split, a, f):
    key = split + "_"
    outer = f[key + "plain"]
    for j, (tr, te) in enumerate(zip(b[key + "tr"], b[key + "te"], strict=True)):
        assert not (tr & te).any()
        x = a[j].astype(float)
        x[te] = outer[te]
        p = x[:, 3, 0]
        q = x[:, 3, 3]
        r = np.divide(p, q, out=np.zeros_like(p), where=q > 0)
        yield tr, te, x, p, q, r


def main():
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    second = times[:, 1] <= 128
    eligible = b["alive"].sum(1) >= 3
    assert not trade[~eligible].any()
    out = {}
    with np.load(NET) as a, np.load(MARK) as f:
        for split in SPLITS:
            key = split + "_"
            pp = {name: np.zeros(len(tie)) for name in MODES}
            for train, te, x, p, q, r in folds(b, split, a[split], f):
                tr = train & ~tie & eligible
                cp = model(q, second, tr, te)
                cr = model(r, trade, tr & second, te)
                extra = np.c_[log(q), log(r)]
                temporal = np.c_[extra, log(x[:, 1, 3]), log(x[:, 1, 0]), log(x[:, 3, 1]), log(x[:, 3, 2])]
                pp["count"][te] = cp * r[te]
                pp["choice"][te] = q[te] * cr
                pp["factor"][te] = cp * cr
                pp["shift"][te] = model(p, trade, tr, te, slope=False)
                pp["platt"][te] = model(p, trade, tr, te)
                pp["joint"][te] = model(p, trade, tr, te, extra)
                pp["timing"][te] = model(p, trade, tr, te, temporal)
                pp["direct"][te] = model(p, trade, tr, te, direct=True)
                pp["offset"][te] = model(p, trade, tr, te, extra, slope=False)
            pp["raw"] = f[key + "plain"][:, 3, 0]
            pp["gate"] = pp["raw"] + (f[key + "strong"][:, 3, 0] - pp["raw"]) / (1 + pp["raw"] / 0.05)
            for name, v in pp.items():
                assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
                out[key + name] = np.where(eligible, v, 0.0)
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
