"""Euclase. Does the next action matter beyond the number lost?

Use a linear probability correction on top of fixed Bayberry prices.
Fit two ridge regressions to actual training events only. A reduced
regression uses current clock features and realized casualty counts.
A full regression also uses first fire, harm, pair damage and trades.
Evaluate the difference at the predicted expectations of both models'
inputs and add it to the casualty forecast. Average each term exactly
by linearity, then clip the final answer. No product of two predicted
marginals. No held forecast or predicted outcome is in the fits.

Primary is the full correction versus unchanged Ready under strict
development transfer. Other runs retain a single channel or pool
players only by side. Peer moves forecast outcomes between living
teammates at inference, preserving team totals. Direct is the same
linear design without intermediate outcomes. Spectator only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, SPLIT, boot, read, v
from bastnasitebay16 import path as bay
from euclasenet16 import path
from euclasescore16 import data, scopes
from monaziteear16 import indices


def terms(z, p=None, swap=False):
    t = z["t"]
    n = len(t["r"])
    live = t["live"]
    fire = z["first"] if p is None else p["turn"]
    hit = z["hit_y"] if p is None else p["hit"]
    trade = z["reply_y"] if p is None else p["reply"]
    attack = hit.reshape(n, 2, 5, 5, 2)
    received = attack.sum(3).reshape(n, 10, 2)
    sent = attack.sum(2)[:, ::-1].reshape(n, 10, 2)
    reply = trade.reshape(n, 10, 5, 2).sum(2)
    channels = np.concatenate([fire[:, :, :2], sent, received, reply], 2) * live[:, :, None]
    if swap:
        channels = channels[np.arange(n)[:, None], indices(live)]
    pos = t["pos"][:, :, 3]
    gear = pos[:, :, 7].clip(0, 6000) / 5000
    role = t["roles"][:, :, :2].sum(2)
    w = np.stack([live, role, gear, pos[:, :, 5] / 100], 2)
    a = (channels[:, :, :, None] * w[:, :, None]).reshape(n, 2, 5, 8, 4).sum(2)
    return (a[:, 0] - a[:, 1]).astype(float)


def fit(x, y, tr):
    xx = x[tr]
    mat = xx.T @ xx
    return np.linalg.solve(mat + 150 * np.eye(len(mat)), xx.T @ y[tr])


def panel(z, s):
    truth = terms(z)
    p = read(z, s, "ready", path)
    expected = terms(z, p)
    swap = terms(z, p, True)
    loss = z["loss"]
    counts = v.counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    grid = v.count_grid(z["count"])
    np.testing.assert_allclose(
        grid[np.arange(len(grid)), loss[:, :5].sum(1).astype(int) + 6 * loss[:, 5:].sum(1).astype(int)], counts
    )
    avg = np.einsum("ij,ijk->ik", p["count"], grid)
    with np.load(bay(s)) as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        base = (f["cost"] * p["count"]).sum(1)
    out = {"base": base}
    opts = dict(full=np.s_[:, :], team=np.s_[:, 0], opening=np.s_[:2, :], damage=np.s_[2:6, :], trade=np.s_[6:, :])
    for k in (*opts, "peer", "direct", "linear"):
        out[k] = np.full(len(loss), np.nan)
    for tr, te in zip(*v.splits(z["d"], z["t"], s), strict=True):
        w = np.c_[v.design(z["source"]["objective"], tr), 0.45 * v.design(z["raw"], tr)]
        x = np.c_[np.ones(len(w)), w]
        y = z["y"] - 0.5
        out["direct"][te] = 0.5 + x[te] @ fit(x, y, tr)
        reduced = np.c_[x, counts]
        input_ = np.c_[x[te], avg[te]]
        ref = input_ @ fit(reduced, y, tr)
        out["linear"][te] = 0.5 + ref
        for name, ix in opts.items():

            def pick(a, ix=ix):
                return a[(slice(None), *ix)].reshape(len(a), -1)

            beta = fit(np.c_[reduced, pick(truth)], y, tr)
            out[name][te] = base[te] + np.c_[input_, pick(expected)[te]] @ beta - ref
            if name == "full":
                out["peer"][te] = base[te] + np.c_[input_, pick(swap)[te]] @ beta - ref
    assert all(np.isfinite(k).all() for k in out.values())
    return {k: a.clip(0, 1) for k, a in out.items()}


def main():
    z = data()
    masks = scopes(z)
    stat = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        p = panel(z, s)
        for model in p:
            if model == "base":
                continue
            for tag, i in masks.items():
                new, old = p[model][i], p["base"][i]
                a, b = (new - z["y"][i]) ** 2, (old - z["y"][i]) ** 2
                rows.append(
                    dict(
                        split=s,
                        model=model,
                        scope=tag,
                        n=len(i),
                        score=a.mean(),
                        base=b.mean(),
                        move=abs(new - old).mean(),
                        **stat[tag](b - a),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "euclaseprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
