"""Ramsdellite. Should timing change the win forecast?

Train the 22-state post-kill outcome model's logistic price with an
extra indicator for a trade within 32 ticks of this reading. Price
both windows then use the clock network's conditional probability
of the early window given trader identity. This assumes independent
timing and double/survival given actor and inputs. Hold the old
identity and survival probabilities fixed, or replace identity
including no trade, preserving conditional double and survival.
Estimate a separate trade-only price with no double or survival
information. Compare to prior forecasts and state-only odds.
One randomly chosen reading per training anchor, all test readings.
All price fits on training outcomes only. Development spectator test.
"""

import numpy as np
import pandas as pd
from hausmanniteprice16 import SAVE, design, expit, groups, logistic, outcomes, standard
from ramsdellitescore16 import GATE, OUT, STEP, actor, assess_one, decode, development, gather, models, read

CLASS = np.minimum((np.arange(22) % 11) // 2, 5)


def price(x, delta, idx, early, y, choose, cv):
    n, k = delta.shape[:2]
    trading = (CLASS < 5) if k == 22 else np.arange(k) < 5
    v = delta[np.arange(n), idx]
    target = np.c_[v, early * 3.0]
    result = np.empty((n, 2, k))
    for tr, te in zip(*cv, strict=True):
        a = np.flatnonzero(tr & choose)
        b = np.flatnonzero(te)
        g = standard(x[np.r_[a, b]], np.arange(len(a)))
        u = g[: len(a)]
        w = g[len(a) :]
        beta = logistic(np.c_[u, target[a]], y[a], penalty=100)
        raw = (w @ beta[: w.shape[1]])[:, None] + delta[b] @ beta[w.shape[1] : -1]
        result[b, 0] = expit(raw)
        result[b, 1] = expit(raw + 3 * beta[-1] * trading)
    return result


def mix(r, stage, q):
    base = decode(stage)["actor"]
    marginal = actor(q)
    frac = np.c_[q[:, :5] + q[:, 5:10], np.zeros(len(q))] / marginal.clip(1e-12)
    constant = stage[:, :22]
    changed = constant * (marginal / base.clip(1e-12))[:, CLASS]
    np.testing.assert_allclose(changed.sum(1), 1, atol=1e-5)
    weight = frac[:, CLASS]
    value = r[:, 0] + weight * (r[:, 1] - r[:, 0])
    return (value * constant).sum(1), (value * changed).sum(1), frac


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    choose = np.zeros(len(frame), bool)
    shuffle = np.random.default_rng(16).permutation(len(frame))
    choose[shuffle[np.unique(z["anchor"][shuffle], return_index=True)[1]]] = True
    x, v = design(z, d)
    idx = outcomes(z)
    short = z["trade"] <= 32
    simple = v[:, ::2, :][:, :6, [0, 4, 5, 6, 8]]
    np.testing.assert_array_equal(CLASS[idx], z["trader"])
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        p = models(z, s)
        stage = gather(GATE, z, s)["stage"]
        old = gather(SAVE, z, s)
        r = price(x, v, idx, short, z["win"], choose, cv)
        u = price(x, simple, z["trader"], short, z["win"], choose, cv)
        preds = {k: old[k] for k in ("state", "early", "stage", "frozen")}
        for k in ("rhythm", "blank", "period", "direct", "spray"):
            q = p[k][:, 2]
            timed, new, frac = mix(r, stage, q)
            preds["clock_" + k] = timed
            preds["replace_" + k] = new
            preds["only_" + k] = (actor(q) * (u[:, 0] + frac * (u[:, 1] - u[:, 0]))).sum(1)
            if k == "rhythm":
                preds["half"] = (old["stage"] + new) / 2
        for dt in STEP:
            h = z["dt"] == dt
            assess_one(rows, z, frame, s, h, "tick" + str(dt), "win", z["win"], preds, "replace_rhythm")
            print(
                s,
                dt,
                {
                    k: round(((v[h] - z["win"][h]) ** 2).mean(), 7)
                    for k, v in preds.items()
                    if k in ["stage", "state", "clock_rhythm", "only_rhythm", "replace_rhythm"]
                },
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "ramsdelliteprice.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
