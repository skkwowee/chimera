"""Schefferite. Value the predicted victim's armor and equipment.

Freeze one-second kill and death probabilities. Compare a uniform
victim assignment and a rotated assignment with the actual model
allocation. Conditional roster prices add current victim resources
centered on the living rivals. Average over independent forecast
marginals. Future outcomes enter training targets only. Development.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import development, e, g, m
from schefferitelayer16 import FILE as LAYER
from schefferitenet16 import FILE
from schefferitescore16 import scopes


def roles(z):
    r, t, u, x, *_ = e.readings()
    idx = np.searchsorted((10 * r + u) * 10**7 + t, (10 * z["r"] + z["u"]) * 10**7 + z["t"])
    for v, key in zip((r, t, u), ("r", "t", "u"), strict=True):
        np.testing.assert_array_equal(v[idx], z[key])
    u = u[idx]
    v = x[idx[:, None], 5 * (u[:, None] < 5) + np.arange(5)]
    gear = np.stack([v[:, :, 5] / 100, v[:, :, 6] / 100, v[:, :, 7] / 4600, v[:, :, 7] > 2898], 2)
    ok = z["ok"][:, :, None]
    centered = gear - (gear * ok).sum(1, keepdims=True) / ok.sum(1, keepdims=True)
    return np.pad(centered * ok, ((0, 0), (1, 1), (0, 0)))


def estimate(z, cv, p, role):
    y = z["win"].astype(float)
    core = np.c_[z["core"], z["margin"]]
    vi = z["y"][:, 2]
    flags = (z["y"][:, 2:] > 0) * 4.0
    features = np.c_[flags, role[np.arange(len(y)), vi] * 2]
    ok = z["ok"]
    rank = ok.cumsum(1) - 1
    shift = np.argsort(~ok, axis=1, kind="stable")[np.arange(len(y))[:, None], (rank - 1) % ok.sum(1, keepdims=True)]
    prob = p[:, 14:21].astype(float)
    death = 1 - p[:, 21].astype(float)
    uniform = prob.copy()
    uniform[:, 1:6] = ok * prob[:, 1:6].sum(1, keepdims=True) / ok.sum(1, keepdims=True)
    rotate = prob.copy()
    rotate[:, 1:6] = ok * prob[np.arange(len(y))[:, None], shift + 1]
    np.testing.assert_allclose(rotate.sum(1), 1, atol=1e-6)
    arms = {k: np.empty(len(y)) for k in ("plain", "named", "uniform", "rotate")}
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        query = st(core[te])
        for name, ext in (("plain", flags), ("named", features)):
            coef = m.logistic(np.c_[x, ext[tr]], y[tr], penalty=120)
            s = (query @ coef[: x.shape[1]])[:, None] + 4 * coef[x.shape[1]] * (np.arange(7) > 0)
            b = 4 * coef[x.shape[1] + 1]
            if name == "named":
                s += 2 * (role[te] @ coef[-4:])
            price = m.expit(s) * (1 - death[te, None]) + m.expit(s + b) * death[te, None]
            arms[name][te] = (prob[te] * price).sum(1)
            if name == "named":
                arms["uniform"][te] = (uniform[te] * price).sum(1)
                arms["rotate"][te] = (rotate[te] * price).sum(1)
    return arms


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(LAYER) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    d = development()[0]
    role = roles(z)
    rows = []
    meta = d.iloc[z["r"]].reset_index(drop=True)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        arms = estimate(z, cv, z[split + "_layer"], role)
        arms["direct"] = (z[split + "_real"] + z[split + "_replicate"]) / 2
        arms["half"] = (z[split + "_real"] + arms["plain"]) / 2
        arms["mix"] = (z[split + "_real"] + arms["named"]) / 2
        for scope, i in scopes(z).items():
            if scope not in ("all", "first", "after"):
                continue
            for a, b in (
                ("plain", "named"),
                ("uniform", "named"),
                ("rotate", "named"),
                ("direct", "plain"),
                ("direct", "half"),
                ("direct", "mix"),
                ("half", "mix"),
            ):
                err = [(arms[k][i, None] - z["win"][i, None]) ** 2 for k in (a, b)]
                g.summarize(rows, meta.iloc[i], "round", split, scope, a + "_vs_" + b, ["win"], *err)
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "schefferiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
