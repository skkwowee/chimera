"""First delayed damage bookmark, recalibrated on held series within each training fold."""

import numpy as np
import pandas as pd
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import folds, pop, read, store, weave
from crocoiteeuclasevoilefuture16 import OUT
from scipy.optimize import brentq
from scipy.special import expit, logit


def select(eligible, p, r, tick, cut):
    idx = np.flatnonzero(eligible & (p >= cut))
    order = idx[np.lexsort((-p[idx], tick[idx], r[idx]))]
    return order[np.unique(r[order], return_index=True)[1]]


def adjust(z, k, te, eligible, pick, p, r, tick, cut, h, y):
    pred = np.zeros(len(pick))
    sizes = []
    for fold, valid in enumerate(z[k + "valid"]):
        ids = te[h[pick]] == fold
        if not ids.any():
            continue
        q = z[k + "pred"][fold]
        idx = select(eligible & valid[h], q, r, tick, cut)
        assert not np.intersect1d(r[idx], r[pick[ids]]).size
        sizes.append(len(idx))
        logits = logit(q[idx])

        def score(v, logits=logits, idx=idx):
            return (expit(logits + v) - y[idx]).sum() + 4 * v

        intercept = brentq(score, -20, 20)
        pred[ids] = expit(logit(p[pick[ids]]) + intercept)
    assert (pred > 0).all()
    return pred, min(sizes)


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    t = read("field", pop)
    z = read("inner", store)
    q = read("support", store)
    q.update(read("sequence", pop))
    h, j = t["h"], t["j"]
    r = a["r"][h]
    tick = a["tick"][h]
    eligible = (h < len(src)) & (t["space"][:, 1] > 1)
    y = t["y"][:, 1]
    sent = t["sent"]
    dt = np.full(len(a["r"]), 9999)
    np.minimum.at(dt, h, sent)
    rows = []
    for k, _, te in folds(b, a["src"]):
        for name in ["linedrift", "rayrange", "both", "wrong", "all"]:
            p = q[k + name][:, 1]
            for cut in [0.12, 0.16, 0.2, 0.25, 0.35]:
                pick = select(eligible, p, r, tick, cut)
                if len(pick) < 2:
                    continue
                hit = pick[y[pick]]
                s, g = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                w = np.random.default_rng(402).multinomial(len(s), np.ones(len(s)) / len(s), size=3000)

                def ci(x, g=g, w=w):
                    return np.quantile(w @ np.bincount(g, x) / (w @ np.bincount(g)), [0.025, 0.975])

                lo, hi = ci(y[pick])
                raw = p[pick]
                err = (raw - y[pick]) ** 2
                info = {}
                if name == "both":
                    cal, size = adjust(z, k, te, eligible, pick, p, r, tick, cut, h, y)
                    delta = (cal - y[pick]) ** 2 - err
                    low, high = ci(delta)
                    info = dict(cal=cal.mean(), least=size, diff=delta.mean(), low=low, high=high)
                    if k == "strict_" and cut == 0.16:
                        for mask in [y[pick], ~y[pick]]:
                            for n in np.flatnonzero(mask)[np.argsort(-raw[mask])[:3]]:
                                i = pick[n]
                                print(r[i], tick[i], j[i], raw[n], cal[n], sent[i], dt[h[i]], t["death"][i])
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=name,
                        cut=cut,
                        rounds=len(np.unique(r[eligible])),
                        possible=len(np.unique(r[y & eligible])),
                        series=len(s),
                        calls=len(pick),
                        hits=len(hit),
                        false=len(pick) - len(hit),
                        early=sum(dt[h[pick]] <= 32),
                        absent=sum(dt[h[pick]] > 128),
                        observed=y[pick].mean(),
                        expected=raw.mean(),
                        lo=lo,
                        hi=hi,
                        median=np.median(sent[hit]) / 64 if len(hit) else np.nan,
                        second=sum(sent[hit] >= 64),
                        brier=err.mean(),
                        **info,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedimitycalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
