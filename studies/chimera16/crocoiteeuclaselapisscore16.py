"""Keep shot-based magnitude fixed. Evaluate full probabilities without
revealing future magnitude. Conditional diagnostics use outcomes only to score."""

import crocoiteeuclaselapisnet16 as net
import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclasekyaniteeval16 import BOARD, OUT, SPLITS, load, score, shot, targets
from scipy.special import expit


def pack(base, prob):
    pos = base[:, 6:]
    neg = base[:, 4::-1]
    out = base.copy()
    prob = np.where(pos == 0, 0, np.where(neg == 0, 1, prob))
    out[:, 6:] = (pos + neg) * prob
    out[:, 4::-1] = (pos + neg) * (1 - prob)
    np.testing.assert_allclose(out + out[:, ::-1], base + base[:, ::-1], atol=1e-10)
    assert not out[base == 0].any()
    return out


def share(base):
    pos = base[:, 6:]
    neg = base[:, 4::-1]
    return np.divide(pos, pos + neg, out=np.full_like(pos, 0.5), where=pos + neg > 0)


def forecasts(a, key, model, c):
    full = c[key + "shot"][:, 10:21]
    ref = c[key + "zero"][:, 10:21]
    main = share(ref)
    bank = {"reference": pack(full, main), "shot": full}
    for name in model.MODES:
        logit = a[key + name][:, None].astype(float)
        raw = expit(logit * (1 if name == "unit" else np.arange(1, 6)))
        bank[name] = pack(full, raw)
    return bank


def evaluate(rows, model, panel, refs, file):
    b, z, d, plan = load()
    y = targets(b)[1]
    m = y.argmax(1) - 5
    i = np.arange(len(m))
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    free = (m != 0) & (np.abs(m) <= size.min(1))
    even = (size[:, 0] == size[:, 1]) & (np.abs(m) == 1)
    print(free.sum(), even.sum(), (m[even] > 0).sum())
    groups = units(dict(r=ids), r, dict(free=free, even=even))
    with np.load(model.FILE) as a, np.load(shot.FILE) as c, np.load(BOARD) as f:
        for split in SPLITS:
            key = split + "_"
            bank = forecasts(a, key, model, c)
            val = {}
            cond = {}
            for name, v in bank.items():
                p = (v * f[key + "base_table"]).sum(1)
                val[name] = np.c_[
                    ((v - y) ** 2).sum(1),
                    -np.log((v * y).sum(1).clip(min=1e-12)),
                    (p - b["win"]) ** 2,
                    ((v - y) @ np.arange(-5, 6)) ** 2,
                ]
                q = share(v)[i, np.abs(m) - 1]
                cond[name] = np.c_[
                    (q - (m > 0)) ** 2, -np.log(np.where(m > 0, q, 1 - q).clip(min=1e-12)), (q > 0.5) != (m > 0)
                ]
            for ref in refs:
                score(rows, d, {"all": plan["all"]}, split, panel, val, ["pmf", "log", "win", "swing"], ref)
                score(rows, d, groups, split, panel, cond, ["sign", "nll", "error"], ref)
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaselapis" + file + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate([], net, "net", ["reference", "actor"], "score")
