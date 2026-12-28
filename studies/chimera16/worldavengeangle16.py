"""Does teammate pressure at separated angles predict the next gun kill? Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengerace16 import OUT, compare, experiment, fit, labels, rotate, run


def geometry(now, u, s, v, mat):
    m = len(u)
    lookup = np.full((len(now), 10, 10), -1)
    lookup[u, s, v] = np.arange(m)
    rev = lookup[u, v, s]
    assert (rev >= 0).all()
    ready = mat[:, 9:11]
    np.testing.assert_allclose(ready[:, 0] * mat[:, 7], ready[:, 1], atol=1e-6)
    vec = now[u, s, :3].astype(float) - now[u, v, :3]
    vec[:, 2] += 18 * (now[u, v, 11] - now[u, s, 11])
    vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-6)
    helpers = s[:, None] // 5 * 5 + np.arange(5)
    ii, j = np.nonzero((helpers != s[:, None]) & (now[u[:, None], helpers, 5] > 0))
    edge = lookup[u[ii], helpers[ii, j], v[ii]]
    assert (edge >= 0).all() and (edge != ii).all()
    weight = ready[edge] * ready[ii]
    angle = np.clip((1 - (vec[ii] * vec[edge]).sum(1)) / 2, 0, 1)
    swap = rotate(ii)

    def pool(x):
        return np.column_stack([np.bincount(ii, col, minlength=m) for col in x.T])

    def both(x):
        return np.c_[x, x[rev]]

    pooled = both(np.c_[pool(ready[edge]), pool(weight)])

    def transform(a):
        return both(pool(weight * a[:, None]))

    cross = transform(angle)
    wrong = transform(angle[swap])
    assert (cross <= pooled[:, [2, 3, 6, 7]] + 1e-7).all()
    return pooled, cross, wrong


def study(*args, cache, rows, calls):
    cb = partial(score, w=args[4], fold=args[5], tick=args[19], calls=calls)
    experiment(*args, cache=cache, rows=rows, audit=[], extension=cb)


def score(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    sign,
    now,
    target,
    fresh,
    mat,
    total,
    state,
    pen,
    value,
    loss,
    winners,
    *,
    w,
    fold,
    tick,
    calls,
):
    truth, lead, _ = labels(tick, u, s, v)
    np.testing.assert_array_equal(target, truth)
    idx, h = np.unique(u, return_inverse=True)
    assert (np.diff(h) >= 0).all()
    pooled, cross, wrong = geometry(now, u, s, v, mat)
    peer = rotate(10 * u + s)
    assert (s == s[peer]).all() and (u == u[peer]).all()
    base = np.c_[mat, pooled]
    designs = {
        "single": mat,
        "pool": base,
        "angle": np.c_[base, cross],
        "shuffle": np.c_[base, wrong],
        "peer": np.c_[mat, pooled[peer], cross[peer]],
    }
    role = mat[:, 2:4]
    flags = sign[:, None] * np.c_[role, 1 - role.sum(1)]
    obs = np.column_stack([total(target * col) for col in flags.T])
    # Match the winner inputs across all forecast paths.
    summary = np.column_stack([total(sign * col) for col in np.c_[mat[:, 9:11], pooled[:, 2:4], cross[:, :2]].T])
    x = np.c_[state, summary]
    reg = torch.cat([pen, pen.new_full((summary.shape[1],), 30)])
    prices = {"state": winners["direct"], "direct": loss(expit((x * value(x, pen=reg)).sum(1)))}
    coef = value(np.c_[x, obs], pen=torch.cat([reg, reg.new_full((3,), 30)]))
    raw = (x * coef[:, :-3]).sum(1)
    null = expit(raw)
    prices["zero"] = loss(null)
    delta = expit(raw[u] + (flags * coef[u, -3:]).sum(1)) - null[u]
    key = u * 10 + v

    def victim(err):
        return (np.bincount(key, err, minlength=len(g) * 10).reshape(-1, 10) ** 2).sum(1) + total(err) ** 2

    def predict(z, event):
        co = np.vstack([fit(z, event, h, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
        rate = np.exp((z * co[fold[u]]).sum(1))
        return rate / (1 + total(rate)[u])

    tests = [
        ("pool", "single"),
        ("angle", "single"),
        ("angle", "pool"),
        ("angle", "shuffle"),
        ("angle", "peer"),
        ("pool", "peer"),
    ]
    for scope, event in [("full", target), ("early", target & (lead[u] <= 0.5))]:
        scores = {}
        for name, z in designs.items():
            p = fresh if scope == "full" and name == "single" else predict(z, event)
            if scope == "full":
                prices[name] = loss(null + total(p * delta))
            err = p - event
            scores[name] = np.c_[
                total(err**2) + total(err) ** 2, victim(err), total(err * role[:, 0]) ** 2, total(err * role[:, 1]) ** 2
            ]
            peak = np.zeros(len(g))
            np.maximum.at(peak, u, p)
            chosen = np.full(len(g), len(p))
            np.minimum.at(chosen, u[p == peak[u]], np.flatnonzero(p == peak[u]))
            for cutoff in [0.2, 0.4, 0.6]:
                sel = use & (peak >= cutoff)
                ok = sel & np.r_[event, False][chosen]
                calls.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        pairs=use[u].sum(),
                        reassigned=(use[u] & (v != v[peer])).sum(),
                        changed=(use[u] & (abs(cross - wrong) > 1e-8).any(1)).sum(),
                        multi=(use & (total(pooled[:, 2]) > 0)).sum(),
                        trades=total(event * role[:, 1])[use].sum(),
                        pred_trade=total(p * role[:, 1])[use].sum(),
                        calls=sel.sum(),
                        correct=ok.sum(),
                        false=(sel & ~ok).sum(),
                        expected=peak[sel].sum(),
                        half=(ok & (lead >= 0.5)).sum(),
                        second=(ok & (lead >= 1)).sum(),
                    )
                )
        compare(rows, meta, g, use, 16, "cross_" + scope, split, scores, tests, ["pair", "victim", "repeat", "trade"])
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "cross_price",
        split,
        prices,
        tests + [("angle", "direct"), ("angle", "zero"), ("direct", "state"), ("single", "direct")],
        ["winner"],
    )
    print(calls[-1], flush=True)


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(study, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeangle16_{key}.csv", index=False, float_format="%.10f")
