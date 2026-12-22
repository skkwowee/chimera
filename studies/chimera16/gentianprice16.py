"""Gentian. Integrate individual survival into the round forecast.

At the kill, score all active pauses. Fit a conditional win model using
the actual casualties over the next two seconds on training games only.
For held games use the Direct network's player death probabilities
integrated over the 1024 possible loss vectors, with zero probability
of a fresh death for any player already dead. Assume independent deaths
given the input. This can assign mass to implausible combinations.
No held outcomes or forecasts enter the fit. Forecasts have identical
training splits with Gentian contact models. Primary strict personal
vs Dahlia Access. Panel includes all active postplant kills too.

Counts uses only how many would be lost relative to roster and phase.
Personal uses each player's HP, gear, current killer, C4, kit and
observed defuse role. Swap rotates the mortality forecasts of living
teammates at test time while keeping their total and count law fixed.
Hazard repeats Personal with the standalone contact-clock network.
Ordinary roster prior and conditional logit use only each outer
training set, no stacked held predictions. Strict uses all ordinary
training snapshots to match Dahlia. Other refits use the subset in
the Isle grid. All data are development.
"""

import numpy as np
import pandas as pd
from dahliavalue16 import ITEM, design, design_inputs, evaluate, first, fit, folds, intercept
from gapfresh16 import rotate
from gentianscore16 import OUT, SPLITS, development, load, read
from scipy.special import expit

STATES = ((np.arange(1024)[:, None] >> np.arange(9, -1, -1)) & 1).astype(float)


def features(z):
    live = z["live"]
    hp = z["x"][:, 1, :, 5] / 100
    stock = z["x"][:, 1, :, 7] / 5000
    pos = np.arange(10)
    hero = pos == z["i"][:, None]
    own = pos // 5 == z["i"][:, None] // 5
    sign = np.where(own, -1.0, 1.0)
    n = live.reshape(-1, 2, 5).sum(2).repeat(5, axis=1)
    base = np.stack([sign, sign / n.clip(1), sign * (n == 1), sign * z["plant"][:, None], np.ones_like(sign)], -1)
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        kit = f["fields"][:, :, 3] & z["plant"][:, None]
        hand = f["fields"][:, :, 0] & ~z["plant"][:, None]
    extra = np.stack([hp, stock, hero, hand, kit, z["x"][:, 1, :, 12]], -1) * sign[..., None]
    return np.concatenate([base, extra], -1) * live[..., None] * 4


def law(risks):
    a = np.ones((len(risks), 1))
    for q in risks.T:
        a = (a[:, :, None] * np.stack([1 - q, q], 1)[:, None, :]).reshape(len(a), -1)
    np.testing.assert_allclose(a.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(a @ STATES, risks, atol=1e-6)
    return a


def panel(z, y, s, raw, designs):
    r = z["r"]
    side = z["sign"]
    won = np.where(side > 0, y[r], 1 - y[r])
    a = z["active"]
    age = z["open"]
    death = (z["lost"] <= 128) & z["live"]
    realized = np.einsum("ij,ijk->ik", death, designs)
    ix, p = read(z, s, "direct")
    _, h = read(z, s, "hazard")

    def individuals(block):
        return block["fate"][:, :, [1, 3, 4]].sum(2).clip(0, 1)

    direct = individuals(p)
    hazard = individuals(h)
    swapped = direct[np.arange(len(ix))[:, None], rotate(z["live"][ix])] * z["live"][ix]
    np.testing.assert_allclose(direct.reshape(-1, 2, 5).sum(2), swapped.reshape(-1, 2, 5).sum(2))
    pred = {k: np.full(len(r), np.nan) for k in ("access", "counts", "personal", "swap", "hazard")}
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
        pred["access"][j] = expit(prior[j] + x[j] @ fit(x[sel], won[sel], 300, prior[sel]))
        for k, keys in [(5, ("counts",)), (11, ("personal", "swap", "hazard"))]:
            beta = fit(np.c_[x[fitrows], realized[fitrows, :k]], won[fitrows], 300, prior[fitrows])
            eta = prior[j] + x[j] @ beta[:-k]
            adjustment = designs[j, :, :k] @ beta[-k:]
            for start in range(0, len(j), 512):
                l = slice(start, start + 512)
                b = j[l]
                chance = expit(eta[l, None] + adjustment[l] @ STATES.T)
                for key in keys:
                    risk = {"swap": swapped, "hazard": hazard}.get(key, direct)[held][l]
                    pred[key][b] = (chance * law(risk)).sum(1)
    for m in pred.values():
        m[side < 0] = 1 - m[side < 0]
        assert np.isfinite(m[ix]).all()
    if s == "strict":
        with np.load(OUT / "dahliavalue-strict-local.npz") as f:
            np.testing.assert_allclose(pred["access"][ix], f["access"][ix], atol=1e-7)
    pred["mix"] = (pred["personal"] + pred["access"]) * 0.5
    np.savez(OUT / f"gentianprice-{s}-local.npz", kills=z["kills"][ix], idx=ix, **{k: v[ix] for k, v in pred.items()})
    return ix, pred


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
        i, p = panel(z, y, s, raw, designs)
        tests = [
            ("access", "personal"),
            ("access", "counts"),
            ("counts", "personal"),
            ("swap", "personal"),
            ("hazard", "personal"),
            ("access", "mix"),
        ]
        groups = dict(all=i, first=i[first(z["r"][i], z["tick"][i], -i)], pre=i[~z["plant"][i]], post=i[z["plant"][i]])
        for label, k in groups.items():
            evaluate(
                rows,
                s,
                "kill",
                label,
                z["frame"].iloc[k].reset_index(drop=True),
                y[z["r"][k]],
                {key: val[k] for key, val in p.items()},
                tests,
                np.ones(len(k)),
            )
            if label == "all":
                for a in rows[-len(tests) :]:
                    print(s, a["ref"], a["model"], a["base"], a["score"], a["low"], a["high"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "gentianprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
