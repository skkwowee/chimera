"""Calibrate probability of any help and conditional identity on three
inner series groups. Untouched outer test predictions receive each map."""

import numpy as np
from crocoiteeuclaseberylgatenest16 import FILE as NEST
from crocoiteeuclaseberylgatenest16 import MODES as HEADS
from crocoiteeuclaseberylgatenet16 import FILE as NET
from crocoiteeuclaseberylgatenet16 import OUT, SPLITS, dataset
from crocoiteeuclasespinelcal16 import fit, predict
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

FILE = OUT / "crocoiteeuclaseberylgatecal-local.npz"
MODES = tuple(h + k for h in HEADS for k in ("raw", "support", "both", "soft"))


def adjust(x, temperature):
    q = x.sum(2)
    v = np.where(q > 0, np.log(q.clip(min=1e-20)) * temperature, -1e6)
    who = softmax(v, axis=1)
    return who[:, :, None] * x / q[:, :, None].clip(min=1e-20)


def main():
    c = dataset()
    out = {}
    with np.load(NEST) as a, np.load(NET) as f:
        for split in SPLITS:
            key = split + "_"
            for mode in HEADS:
                inner = a[key + mode].astype(float)
                raw = f[key + mode].astype(float)
                out[key + mode + "raw"] = raw
                start = 0
                for tr, te in zip(c[key + "tr"], c[key + "te"], strict=True):
                    x = inner[start : start + tr.sum()]
                    start += tr.sum()
                    valid = tr & c["unique"] & ~c["prior"] & c["live"].any(1)
                    u = x[valid[tr]]
                    y = c["help"][valid]
                    z = raw[te]
                    score = z.sum((1, 2))
                    w = c["winner"][valid][y]
                    p = u[y].sum(2)
                    logits = np.where(p > 0, np.log(p.clip(min=1e-20)), -1e6)

                    def loss(s, logits=logits, w=w):
                        return (logsumexp(logits * s, axis=1) - (logits * s * w).sum(1)).sum() + 5 * (s - 1) ** 2

                    temp = minimize_scalar(loss, bounds=(0.25, 3), method="bounded").x
                    for name, penalty in (("support", 10.0), ("both", 10.0), ("soft", 50.0)):
                        beta = fit(u.sum((1, 2)), y, penalty)
                        prob = predict(score, beta)
                        out.setdefault(key + mode + name, np.full_like(raw, np.nan))[te] = prob[:, None, None] * adjust(
                            z, temp if name == "both" else 1.0
                        )
                assert start == len(inner)
    for p in out.values():
        assert np.isfinite(p).all() and not p[~c["live"]].any() and p.sum((1, 2)).max() <= 1.000001
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
