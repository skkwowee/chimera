"""Map predicted gun sequences to round odds on matched outer folds.

Observe which deaths occur only in the training design. Integrate
the no-kill path and all one- or two-kill paths with their own cutoff
gear, carrier and health. Compare the full mixture with kill difference,
first gun kill, earlier damage-survival forecasts and pooled exposure.
The clock stops at the second kill. Later events still affect who wins.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit
from volleyfirst16 import folds
from volleygrid16 import SECOND, read, sequences
from volleyjoint16 import NET, STATE, encode


def participant(g):
    sign = np.where(J >= 5, 1.0, -1.0)
    return np.stack([sign * g[key][:, slot] for slot in (J, I) for key in ["health", "gear", "carrier"]], axis=2)


def observed(t, impact):
    idx, w, a, b = sequences(t)
    terms = np.zeros((len(t["r"]), impact.shape[2]))
    for k in (a, b):
        sel = k >= 0
        np.add.at(terms, idx[sel], w[sel, None] * impact[idx[sel], k[sel]])
    return terms


def response(x, y, outcome, points, a, b):
    m = fitlog(np.c_[x[a], outcome[a] @ points], y[a])
    slope = m.coef_[0]
    k = x.shape[1]
    return expit((x[b] @ slope[:k] + m.intercept_[0])[:, None] + points @ slope[k:])


def named(x, y, state, terms, impact, a, b, none, single, two):
    k = x.shape[1]
    m = fitlog(np.c_[x[a], 3 * state[a, 1:], terms[a]], y[a])
    beta = m.coef_[0]
    base = x[b] @ beta[:k] + m.intercept_[0]
    values = 3 * np.r_[0, beta[k : k + 10]]
    change = impact[b] @ beta[k + 10 :]
    once = base[:, None] + change
    p = none * expit(base) + (single * expit(once + values[1 + I // 5])).sum(1)
    for lo in range(0, len(p), 384):
        j = slice(lo, lo + 384)
        pair = once[j, :, None] + values[STATE] + change[j][:, SECOND]
        p[j] += (two[j] * expit(pair)).sum((1, 2))
    return p


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    t = read()
    r = t["r"]
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    g, _ = data()
    np.testing.assert_array_equal(r, g["r"])
    incident = participant(g)
    terms = observed(t, incident)
    target = encode(t)[0]
    points = 3 * np.eye(11)[:, 1:]
    first = np.zeros((11, 3))
    first[0, 0] = 1
    first[1::2, 1] = 1
    first[2::2, 2] = 1
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        with np.load(OUT / f"volleyjoint-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r[use])
            masses = {k: f[k] for k in ["full", "reuse", "pool", "peer"]}
            single, two = f["single"], f["two"]
        with np.load(OUT / f"cascadevalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            pred = {k: f[k] for k in ["base", "direct", "pair"]}
            pred["wider"] = f["full"]
        pred.update({k: np.zeros(use.sum()) for k in [*masses, "net", "first", "named"]})
        for a, b in groups:
            m = b[use]
            common = response(x, y, target, points, a, b)
            for key, p in masses.items():
                pred[key][m] = (common * p[m]).sum(1)
            pred["net"][m] = (masses["full"][m] * response(x, y, target, 3 * NET, a, b)).sum(1)
            pred["first"][m] = (masses["full"][m] * response(x, y, target, 3 * first, a, b)).sum(1)
            pred["named"][m] = named(x, y, target, terms, incident, a, b, masses["full"][m, 0], single[m], two[m])
        for p in pred.values():
            assert ((p > 0) & (p < 1)).all()
        np.savez(OUT / f"volleyvalue-{split}-local.npz", r=r[use], **pred)
        contrasts = [("full", k) for k in pred if k != "full"] + [
            ("named", k) for k in ("full", "direct", "wider", "base")
        ]
        for pool, mask in [("both", use), ("core", r < n), ("extra", r >= n)] if split == "strict" else [("held", use)]:
            f = d.iloc[r[mask]]
            w = weights(f)
            sel = mask[use]
            for k, ref in contrasts:
                rows.append(
                    dict(
                        task="pre",
                        pool=pool,
                        split=split,
                        model=k,
                        ref=ref,
                        **compare(f, y[mask], pred[ref][sel], pred[k][sel], w),
                    )
                )
        if split in ("maps", "teams"):
            with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
                base, old = f["base"], f["full"]
            test = dict(base=base)
            ii = r[use]
            ok = (base[ii] > 0) & (base[ii] < 1)
            for k, p in pred.items():
                if k == "base":
                    continue
                q = base.copy()
                q[ii[ok]] = expit(logit(base[ii[ok]]) + 0.5 * (logit(p[ok]) - logit(pred["base"][ok])))
                test[k] = q
            np.testing.assert_allclose(test["pair"], old, rtol=0, atol=1e-12)
            for row in report(dev, split, test, contrasts):
                rows.append(dict(task="all", pool="core", **row))
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "volleyvalue.csv", index=False)
    print(df.query("pool=='both' or (task=='all' and ref=='base')").iloc[:, :9].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
