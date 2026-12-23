"""What would each casualty remove from the surviving side?
Fit on observed margin and lost relative resources in training rounds.
At scoring, integrate over forecast margin and approximate the resource
correction by its expectation using the ten marginal death risks.
This does not assume access to realized survivors or their future HP.
"""

import numpy as np
import pandas as pd
from adamitenet16 import rotate
from crocoiteaidnet16 import k
from crocoiteaidscore16 import base, data, g, groups, m, truth


def inventory(z):
    x = z["x"][:, 2]
    live = z["live"]
    team = np.arange(10) < 5
    sign = np.where(team, -1.0, 1.0)
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 4500
    armor = x[:, :, 6] / 100
    exposed = (z["clear"][:, 2] & live[:, :, None] & live[:, None, :] & (team[:, None] != team[None, :])).any(1)
    at = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]
    log = k.events()["take"]

    def count(dt):
        return np.searchsorted(log, at - dt, "right") - np.searchsorted(log, at - dt - 32, "right")

    vol = count(0)
    h = np.stack([hp, gear, armor, gear * hp, exposed, exposed * hp, vol], 2)

    def centered(v):
        v = v * live[:, :, None]
        avg = v.reshape(len(x), 2, 5, -1).sum(2) / live.reshape(len(x), 2, 5, 1).sum(2).clip(1)
        return (v - avg.repeat(5, axis=1)) * live[:, :, None] * sign[None, :, None]

    def gap(v):
        return (v * live * sign).sum(1)

    scores = np.c_[gap(vol), gap(exposed * hp * gear), gap(gear * hp), gap(armor)]
    return centered(h), scores, gap(count(32))


def price(z, bank, split, cv, win, delta, dead):
    x = base(z)
    h, extra, past = inventory(z)
    forecasts = bank[split + "_full"]
    margin = forecasts[:, 10:21]
    peer = rotate(z["live"])
    shuffled = np.take_along_axis(forecasts[:, :10], peer, 1)
    loss = np.einsum("ni,nij->nj", dead, h)
    risk = forecasts[:, :10]
    expected = np.einsum("ni,nij->nj", risk, h)
    swapped = np.einsum("ni,nij->nj", shuffled, h)
    specs = dict(
        base=(0, 0),
        health=(0, 1),
        gear=(0, 4),
        exposed=(0, 6),
        all=(0, 7),
        count=(1, 0),
        delay=(-1, 0),
        status=(4, 0),
        rich=(4, 4),
    )
    result = {}
    for tr, te in zip(*cv, strict=True):
        for name, (c, u) in specs.items():
            obs = np.c_[x, extra[:, :c]] if c >= 0 else np.c_[x, past]
            core, st = m.transform(obs, tr)
            held = st(obs[te])
            n = core.shape[1]
            coef = m.logistic(np.c_[core, 4 * delta[tr], loss[tr, :u]], win[tr], penalty=120)
            line = (held @ coef[:n])[:, None] + 4 * np.arange(-5, 6) * coef[n]
            for tag, adjust in [(name, expected)] + ([(name + "wrong", swapped)] if u else []):
                v = m.expit(line + (adjust[te, :u] @ coef[n + 1 :])[:, None])
                result.setdefault(tag, np.zeros(len(x)))[te] = (v * margin[te]).sum(1)
    return result


def main():
    d, z, bank = data()
    win = d.win.to_numpy()[z["r"]].astype(float)
    dead, delta, _, _ = truth(z)
    units = groups(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        v = price(z, bank, split, cv, win, delta, dead)
        for scope, (r, reduce) in units.items():
            err = {name: reduce(((p - win) ** 2)[:, None]) for name, p in v.items()}
            for name in err:
                if name == "base":
                    continue
                g.summarize(
                    rows,
                    d.iloc[r].reset_index(drop=True),
                    "price",
                    split,
                    scope,
                    "base_vs_" + name,
                    ["win"],
                    err["base"],
                    err[name],
                )
                if name + "wrong" in err:
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        "wrong_vs_" + name,
                        ["win"],
                        err[name + "wrong"],
                        err[name],
                    )
            if scope == "round":
                print(split, {k: round(v.mean(), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
