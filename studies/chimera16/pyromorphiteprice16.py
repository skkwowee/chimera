"""Pyromorphite. Do identities add win information at fixed losses?
After fitting train-only prices on observed changes, integrate over
the held joint count forecasts. For each possible count, use expected
access lost conditional on that side's count alone. This replaces a
nonlinear average with a plug-in estimate. Flat uses equal weights over
feasible sets. Wrong rotates assignments among living teammates.
"""

import numpy as np
import pandas as pd
from mimetitebridge16 import forms, law
from mimetitefinal16 import estimate
from pyromorphitenet16 import REF, targets
from pyromorphitescore16 import (
    CODE,
    COUNT,
    FILE,
    SETS,
    costs,
    development,
    distributions,
    g,
    load,
    m,
    masks,
    objective,
    read,
    realized,
    roster,
)


def collapse(v, q):
    code = np.eye(6)[COUNT]
    n = v @ code
    return ((v * q) @ code) / n.clip(min=1e-12)


def conditions(z, idx, prob, qs, center=True):
    live = z["live"].reshape(-1, 2, 5)
    valid = ((~live) @ SETS.T == 0).astype(float)
    train = []
    hold = {k: [] for k in prob}
    for q in qs:
        avg = collapse(valid, q) if center else np.zeros((*idx.shape, 6))
        train.append(realized(q, idx) - realized(avg, COUNT[idx]))
        for name, v in prob.items():
            hold[name].append(collapse(v, q) - avg)
    return np.stack(train, 2), {k: np.stack(v, 3) for k, v in hold.items()}


def price(z, cv, x, delta, actual, possible, mass, scale=4):
    ct = z["u"] >= 5
    sign = np.where(ct, -1.0, 1.0)
    result = {k: np.zeros(len(x)) for k in possible}
    i, j = np.indices((6, 6)).reshape(2, -1)
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(x, tr)
        h = (actual[tr, 1] - actual[tr, 0]) * sign[tr, None]
        coef = m.logistic(np.c_[base, delta[tr] * 4, h * scale], z["win"][tr].astype(float), penalty=120)
        n = base.shape[1]
        common = (st(x[te]) @ coef[:n])[:, None] + 4 * coef[n] * (j - i)
        for key, v in possible.items():
            term = (v[te] @ coef[n + 1 :]) * scale
            us = np.where(ct[te, None], term[:, 1], term[:, 0])
            them = np.where(ct[te, None], term[:, 0], term[:, 1])
            p = m.expit(common + them[:, j] - us[:, i])
            result[key][te] = (p * mass[te]).sum(1)
    return result


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    access = objective(z, w)[0][:, :, 0]
    best, total = costs(access)
    idx = targets(z)[-1].reshape(-1, 2, 5) @ CODE
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            ref = estimate(z, cv, x, b - a)
            pred = dict(base=(ref[:, j - i + 5] * mass).sum(1))
            prob = distributions(bank[split], z["live"])
            for name, q, center in (
                ("best", [best], True),
                ("total", [total], True),
                ("joint", [best, total], True),
                ("raw", [best, total], False),
            ):
                actual, possible = conditions(z, idx, prob, q, center)
                out = price(z, cv, x, b - a, actual, possible, mass)
                pred[name] = out["named"]
                if name in ("joint", "raw"):
                    for k in ("flat", "wrong"):
                        pred[name + k] = out[k]
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for v, u in [("base", k) for k in ("best", "total", "joint", "raw")] + [
                    (k + s, k) for k in ("joint", "raw") for s in ("flat", "wrong")
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, v + "_vs_" + u, ["win"], loss[v][ix], loss[u][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
