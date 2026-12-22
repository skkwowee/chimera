"""Heather. Do joint casualties change current round-win pricing?

Reuse Gentian's conditional prices for each pair of casualty counts.
Fit the same five interactions with observed counts on training games
only. Integrate the 36 prices using held forecasts on each active
clock. Reproduce the strict and transfer baseline before comparisons.
Primary strict is the equal Access and Graph blend against Access and
Gentian Counts, the previous exploratory reference. Product holds
Graph marginals fixed and removes dependence, Independent retrains
without pair or count interactions. Equal blends throughout except Raw.

Rule sets T win on CT elimination with at least one T survivor, CT win
on T elimination when the bomb was neither planted nor drawn and a CT
remains. These are heuristics. Direct and Sequence can assign weight
to physically implausible simultaneous endings. Never treat an
estimated survival as a known result. Development spectator study.
"""

import numpy as np
import pandas as pd
from gentianprice16 import design, design_inputs, development, evaluate, features, first, fit, folds, intercept, law
from heatherscore16 import OUT, SPLITS, STATES, count_law, gentian, load, read
from scipy.special import expit

GRID = np.stack(np.unravel_index(np.arange(36), (6, 6)), 1)


def panel(z, y, s, raw, designs):
    r = z["r"]
    side = z["sign"]
    won = np.where(side > 0, y[r], 1 - y[r])
    a = z["active"]
    age = z["open"]
    death = (z["lost"] <= 128) & z["live"]
    realized = np.einsum("ij,ijk->ik", death, designs)
    ix = np.flatnonzero(a & z["test"][s].any(0))
    prices = np.full((len(r), 36), np.nan)
    with np.load(OUT / "islegrid-local.npz") as f:
        train = f[s + "_train"]
        rid = f["r"]
    if s == "strict":
        rid = np.arange(len(y))
        train = folds(z["dev"], rid, s)[0]
    for t, u, v in zip(train, z["train"][s], z["test"][s], strict=True):
        sel = u & age
        fitrows = u & a
        held = v[ix]
        j = ix[held]
        if not len(j):
            continue
        assert not u[j].any()
        tr = rid[t]
        np.testing.assert_array_equal(u, np.isin(r, tr))
        mu = z["regular"][tr].mean(0)
        sd = z["regular"][tr].std(0).clip(0.05)
        xx = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
        prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ fit(xx, y[tr], 100)) * side
        x = intercept(design(raw["access"], sel))
        beta = fit(np.c_[x[fitrows], realized[fitrows, :5]], won[fitrows], 300, prior[fitrows])
        eta = prior[j] + x[j] @ beta[:-5]
        adj = designs[j, :, :5] @ beta[-5:]
        # Equal marginal effect per living actor on each side.
        shape = z["live"][j].reshape(-1, 2, 5).sum(2)
        byside = adj.reshape(-1, 2, 5).sum(2) / shape
        prices[j] = expit((eta[:, None] + byside @ GRID.T) * side[j, None])
    rawprice = prices[ix]
    with np.load(OUT / f"gentianprice-{s}-local.npz") as f:
        np.testing.assert_array_equal(ix, f["idx"])
        access = f["access"]
        old = f["counts"]
    _, data = gentian(z, s, "direct")
    oldrisk = data["fate"][:, :, [1, 3, 4]].sum(2).clip(0, 1)
    check = (rawprice * count_law(law(oldrisk))).sum(1)
    np.testing.assert_allclose(old, check, atol=1.0e-7)
    return ix, access, old, rawprice


def forecasts(z, s, i, access, old, price):
    teams = z["live"][i].reshape(-1, 2, 5).sum(-1)
    out = teams[:, None, :] == GRID[None, :, :]
    terminal = out[:, :, 0] ^ out[:, :, 1]
    force = terminal & (out[:, :, 1] | z["locked"][i, None])
    rule = np.where(force, out[:, :, 1].astype(float), price)
    pred = dict(access=access, gentian=(access + old) / 2)
    for name in ("graph", "independent", "counts", "sequence", "neutral", "untimed"):
        _, p = read(z, s, name)
        dist = p["dist"]
        q = count_law(dist)
        value = (q * price).sum(1)
        pred[name] = (access + value) / 2
        if name in ("graph", "sequence"):
            pred[name + "_raw"] = value
            decorrelated = count_law(law((dist @ STATES).clip(0, 1)))
            pred[name + "_product"] = (access + (price * decorrelated).sum(1)) / 2
            pred[name + "_rule"] = (access + (rule * q).sum(1)) / 2
    return pred


def main():
    z, _ = load()
    d, h = development()[:2]
    y = d.win.to_numpy(float)
    z["dev"] = d
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    designs = features(z)
    rows = []
    for s in SPLITS:
        i, access, old, price = panel(z, y, s, raw, designs)
        p = forecasts(z, s, i, access, old, price)
        np.savez(OUT / f"heatherprice-{s}-local.npz", idx=i, kills=z["kills"][i], surface=price, **p)
        tests = [
            ("gentian", "graph"),
            ("independent", "graph"),
            ("counts", "graph"),
            ("graph_product", "graph"),
            ("access", "graph"),
            ("graph", "graph_rule"),
            ("graph", "graph_raw"),
            ("gentian", "sequence"),
            ("graph", "sequence"),
            ("sequence_product", "sequence"),
            ("access", "sequence"),
            ("neutral", "sequence"),
            ("untimed", "sequence"),
            ("sequence", "sequence_rule"),
            ("sequence", "sequence_raw"),
        ]
        b = np.arange(len(i))
        groups = dict(all=b, first=b[first(z["r"][i], z["tick"][i], -i)], pre=b[~z["plant"][i]], post=b[z["plant"][i]])
        for label, k in groups.items():
            evaluate(
                rows,
                s,
                "kill",
                label,
                z["frame"].iloc[i[k]].reset_index(drop=True),
                y[z["r"][i[k]]],
                {key: val[k] for key, val in p.items()},
                tests,
                np.ones(len(k)),
            )
            if label == "all":
                for a in rows[-len(tests) :]:
                    print(s, a["ref"], a["model"], a["base"], a["score"], a["low"], a["high"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "heatherprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
