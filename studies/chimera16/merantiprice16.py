"""Meranti. Can a plant forecast and a casualty forecast jointly price T wins?

Exploratory. Fit only the realized training outcomes inside the same
outer split. Test all eight hypothetical combinations of plant by
15 seconds and manpower change by five, assigning probability as the
product of two held marginals. Independence is an approximation.
Objective inputs are held fixed between win heads. Compare to predicting
the round directly, to pricing one event and to changing either set of
weights. Balance heads vary but the plant probability is always the
Race forecast except for Static. The log odds correction to Rowan
Credit holds its scores fixed and never trains on held predictions.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from jarrahvalue16 import logistic, odds
from merantibank16 import FILE
from merantinet16 import path
from merantivalue16 import predictors, prepare
from rotateroute16 import bootstrap
from scipy.special import expit


def forecast(d, z, g, raw, s):
    r = z["r"]
    with np.load(OUT / f"merantivalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        plant = f["plant15"]
        static = f["static"]
        race = f["win"]
        np.testing.assert_array_equal(f["hit"], z["targets"]["plant15"])
    win = z["targets"]["win"]
    balance = np.array([0, 1, 2, 3, 1, 2, 3])[g["path"]]
    obs = dict(plant=z["targets"]["plant15"].astype(int), cost=balance)
    obs["both"] = balance * 2 + obs["plant"]
    rates = {}
    for name in ("tree", "parallel", "cas"):
        with np.load(path(s, name)) as f:
            np.testing.assert_array_equal(f["r"], r)
            p = f["pred"][:, :7].astype(float)
            rates[name] = np.c_[p[:, 0], p[:, 1:4] + p[:, 4:]]
    shape = {"cost": 4, "plant": 2, "both": 8}
    price = {k: np.full((len(r), m), np.nan) for k, m in shape.items()}
    for tr, te in zip(*folds(d, r, s), strict=True):
        assert not np.intersect1d(r[tr], r[te]).size
        x = np.c_[design(z["simple"], tr), design(raw, tr)]
        n = x.shape[1] + 1
        for k, m in shape.items():
            code = np.eye(m)[:, 1:]
            fitted = logistic(x[tr], code[obs[k][tr]], win[tr])
            base = fitted[0] + x[te] @ fitted[1:n]
            price[k][te] = expit(base[:, None] + code @ fitted[n:])

    def plant_mass(p):
        return np.c_[1 - p, p]

    def joint(k, p):
        return (rates[k][:, :, None] * plant_mass(p)[:, None]).reshape(-1, 8)

    probs = dict(
        race=race, cost=(rates["tree"] * price["cost"]).sum(1), plant=(plant_mass(plant) * price["plant"]).sum(1)
    )
    for k in rates:
        probs[k] = (joint(k, plant) * price["both"]).sum(1)
    probs["static"] = (joint("tree", static) * price["both"]).sum(1)
    if s == "strict":
        credit = load(f"rowanblend-{s}-clock", r, "credit")[0]
        probs["credit"] = credit
        probs["transfer"] = expit(odds(credit) + odds(probs["tree"]) - odds(race))
    assert all(np.isfinite(a).all() for a in probs.values())
    return probs


def main():
    d = development()[0]
    z = prepare(d)
    raw = predictors(z)["race"]
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(z["r"], g["r"])
    results = []
    for s in SPLITS:
        probs = forecast(d, z, g, raw, s)
        err = {k: (p - z["targets"]["win"]) ** 2 for k, p in probs.items()}
        scopes = dict(all=np.arange(len(raw)), late=np.flatnonzero(z["left"] <= 25), first=z["g"]["first"])
        for scope, idx in scopes.items():
            boot = bootstrap(d, z["r"][idx])
            for ref, key in [
                ("race", "tree"),
                ("race", "cost"),
                ("race", "plant"),
                ("cost", "tree"),
                ("plant", "tree"),
                ("cas", "tree"),
                ("parallel", "tree"),
                ("static", "tree"),
                ("credit", "transfer"),
            ]:
                if ref not in err:
                    continue
                a, b = err[ref][idx], err[key][idx]
                results.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=ref,
                        model=key,
                        n=len(idx),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )
    q = pd.DataFrame(results)
    q.to_csv(OUT / "merantiprice.csv", index=False, float_format="%.9f")
    print(q.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
