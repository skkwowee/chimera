"""Onyx. Integrate a helper's predicted response into a win forecast.

Same +38 sampled screen population as the network. Five response
branches by +128, from no shot through safe trade. Use a shrinkage
estimate of their probabilities. Fit path prices and direct win odds
on the training fold, integrating only forecasts on the held side.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from onyxgear16 import features
from onyxscore16 import OUT, SPLITS, bootstrap, development, load, read, tasks, truth
from scipy.special import expit


def forecast(z, s, x, outcome):
    y = z["win"].astype("f")
    prob = np.full_like(outcome, np.nan)
    direct = np.full_like(y, np.nan)
    price = np.full_like(prob, np.nan)
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        u = scale(x, tr)(x)
        a = u[tr]
        b = u[te]
        reg = np.eye(a.shape[1], dtype="f") * 1200
        reg[0, 0] = 0
        pred = (b @ np.linalg.solve(a.T @ a + reg, a.T @ outcome[tr])).clip(0, 1)
        prob[te] = pred / pred.sum(1, keepdims=True)
        direct[te] = expit(b @ logistic(a, y[tr]))
        w = logistic(np.c_[a, 4 * outcome[tr]], y[tr])
        price[te] = expit((b @ w[:-5])[:, None] + 4 * w[None, -5:])
    return dict(hit=prob[:, 2:].sum(1), trade=prob[:, 4], fire=1 - prob[:, 0], win=(price * prob).sum(1), direct=direct)


def main():
    z = load()
    y = tasks(truth(z))
    y["direct"] = y["win"]
    fired = y["fire"] > 0
    hit = y["hit"] > 0
    assert np.all(~hit | fired)
    group = fired.astype(int) + hit + z["clean"] + z["trade"]
    outcome = np.eye(5, dtype="f")[group]
    stat = bootstrap(development()[0], z["r"])
    rows = []
    for s in SPLITS:
        p = forecast(z, s, features(z, "align"), outcome)
        others = {k: forecast(z, s, features(z, k), outcome) for k in ("blind", "peer", "stale")}
        others["net"] = tasks(read(z, s, "align"))
        others["direct"] = {"win": p["direct"]}
        for ref, q in others.items():
            for name in p:
                if name not in q:
                    continue
                a = (q[name] - y[name]) ** 2
                b = (p[name] - y[name]) ** 2
                assert np.isfinite(a + b).all()
                rows.append(dict(split=s, task=name, ref=ref, n=len(a), base=a.mean(), score=b.mean(), **stat(a - b)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "onyxaim.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict'").to_string(index=False))


if __name__ == "__main__":
    main()
