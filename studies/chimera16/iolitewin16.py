"""Iolite. Price net kills, trades, delayed untraded losses and delayed
first untraded losses using actual outcomes in each training fold.
Substitute held forecasts at prediction. Only the observed diagnostic
uses later facts at scoring. Compare with the complementary Benitoite
direct model at the first eligible clock per round. Development only.
"""

import numpy as np
import pandas as pd
from benitoitewin16 import board, net
from ioliteatt16 import path
from iolitelife16 import path as adjust
from iolitenet16 import DIRECT, OUT, SPLIT, data, read
from iolitescore16 import record, scope


def price(z, s, extra=True):
    x = board(z)[1]
    y = z["win"].astype(float) - 0.5
    n = len(y)
    hazard = read(z, s, "hazard")
    p = dict(
        tree=net(hazard[..., DIRECT]), heads=net(hazard[..., 7:]), observed=net(z["truth"][..., DIRECT].astype(float))
    )
    if extra:
        p.update({k: net(read(z, s, k, path)[..., DIRECT]) for k in ("mean", "attend")})
        p.update({k: net(read(z, s, k, adjust)[..., DIRECT]) for k in ("gate", "both", "net")})
        p["joint"] = net(read(z, s, "joint")[..., DIRECT])
    out = {}
    for u, b in zip(*z[s], strict=True):
        a = (x / np.sqrt((x[u] ** 2).mean(0)).clip(0.08)).clip(-5, 5)
        for tag, size in (("", 4), ("_single", 1), ("_none", 0)):
            train = np.c_[a[u], 4 * p["observed"][u, :size]]
            w = np.linalg.solve(train.T @ train + 180 * np.eye(train.shape[1]), train.T @ y[u])
            direct = 0.5 + a[b] @ w[: a.shape[1]]
            if not size:
                out.setdefault("direct", np.zeros(n))[b] = direct.clip(0, 1)
                continue
            for k, values in p.items():
                adj = 4 * values[b, :size] @ w[a.shape[1] :]
                out.setdefault(k + tag, np.zeros(n))[b] = (direct + adj).clip(0, 1)
    return out


def main():
    rows = []
    z = data()
    use = scope(z)
    for s in SPLIT:
        p = price(z, s)
        if s == "strict":
            np.testing.assert_allclose(((p["direct"] - z["win"]) ** 2).mean(), 0.1438763315, atol=1e-8)
        for k in ("tree", "tree_single", "heads", "mean", "attend", "joint", "observed", "gate", "both", "net"):
            for ref in ("direct",) if k == "tree" else ("direct", "tree"):
                record(rows, z, s, k, ref, dict(win=(p[k] - z["win"]) ** 2), dict(win=(p[ref] - z["win"]) ** 2), use)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "iolitewin.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and model=='tree' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
