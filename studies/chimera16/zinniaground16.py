"""Zinnia. Model pressure at an unheld bomb's release point.

Restrict scores to injury clocks where no living T holds the bomb.
Keep all clocks for fitting, adding gated features to Named and
deploying them only on unheld clocks. Age includes death and freeze
status. Ground adds access, inferred closing and contest at the release
origin. Move estimates displacement over 16 ticks through impact.
Swap reverses sides' release pressure at inference. Pickup in five
seconds uses logistic models trained solely on unheld clocks with
recorded releases. No future action or release enters prediction.
The primary is 15-second plant Brier, Ground vs Named on strict.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from zinniadrop16 import DROP
from zinniavalue16 import (
    OUT,
    count_grid,
    counts,
    design,
    evaluate,
    first,
    fit,
    folds,
    inputs,
    intercept,
    load,
    offset,
    price_head,
    roles,
    setup,
    splits,
)


def features(z):
    t = z["t"]
    with np.load(DROP) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        obs = f["record"]
        picked = f["wait"] <= 320
    yes, dt, died, pre = obs[:, :4].T
    assert not (yes.astype(bool) & z["carried"]).any()
    age = np.c_[yes, died, pre, np.log1p(dt), yes * np.exp(-dt / 2), yes * (dt == 0)]
    i = np.arange(len(dt))[:, None]
    live = t["live"][i, t["order"]]
    pos = t["pos"][i, t["order"]]

    def distance(k):
        return np.linalg.norm(pos[:, :, k, :3] - obs[:, None, 4:7], axis=2)

    gap = distance(3)
    move = (distance(1) - gap).clip(-65, 65) / 60
    hunt = np.exp(-gap / 500) * live

    def team(x):
        return x.reshape(len(dt), 2, 5)

    near = team(np.where(live, gap, 5000)).min(2)
    close = np.stack(
        [
            team(hunt).sum(2),
            team(hunt).max(2),
            team(hunt * move).sum(2),
            np.tanh(near / 1200),
            team(hunt * pos[:, :, 3, 5] / 100).sum(2),
            team(np.exp(-gap / 140) * live).sum(2),
        ],
        axis=-1,
    )

    def geom(x):
        a, b = x.transpose(1, 0, 2)
        return (
            np.c_[
                a,
                b,
                a - b,
                a[:, 0] * b[:, 0],
                np.tanh((a[:, 3] - b[:, 3]) * 3),
                a[:, 0] * np.exp(-(115 - z["clock"]).clip(0) / 10),
            ]
            * yes[:, None]
        )

    return age, geom(close), geom(close[:, ::-1]), picked


def run(z, s, data, role, transition, age, loc, swap, picked):
    pressure, state, plant, end = data
    t, r, d, y = z["t"], z["r"], z["d"], z["y"]
    n = len(r)
    use = ~z["carried"]
    good = age[:, 0] > 0
    with np.load(OUT / f"zinniavalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        pred = {k: dict(named=f[a]) for k, a in (("win", "named"), ("plant", "p_named"), ("end", "e_named"))}
        obj = f["objective"]
    pred["pickup"] = {}
    law = load(t, s, "joint")[0]
    lost = z["loss"]
    terms = counts(z["count"], lost[:, :5].sum(1), lost[:, 5:].sum(1))
    orient = np.c_[terms[:, :6] * z["side"][:, None], terms[:, 6:]]
    rolesum = (lost[..., None] * role).sum(1)
    transum = (lost[..., None] * transition).sum(1)
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        np.testing.assert_array_equal(tr[r], a[j])
        np.testing.assert_array_equal(te[r], b[j])
        u, v = a[j], b[j] & use
        prior = offset(z, tr, False)
        grid = count_grid(z["count"][v])
        alt = grid.copy()
        alt[:, :, :6] *= z["side"][v, None, None]
        balance = (prior, terms, grid, role, rolesum, z["peer"])
        transit = (np.zeros(n), orient, alt, transition, transum, z["peer"])
        for k, add in (("age", age), ("ground", np.c_[age, loc]), ("swap", np.c_[age, loc])):
            if k == "swap" and s != "strict":
                continue
            if k == "swap":
                add[v, age.shape[1] :] = swap[v]
            x = intercept(design(np.c_[pressure, add * z["side"][:, None]], u))
            g = intercept(design(np.c_[state, add], u))
            p = price_head(u, v, g, plant, *transit, one=True)
            q = (1 - p) * price_head(u & ~plant, v, g, end, *transit, one=True)
            w = [price_head(u & mask, v, x, y, *balance, one=True) for mask in (plant, end, ~(plant | end))]
            win = p * w[0] + q * w[1] + (1 - p - q) * w[2]
            for task, matrix in (("plant", p), ("end", q), ("win", win)):
                value = (law[v] * matrix).sum(1)
                if task == "win":
                    value = (value + obj[v]) / 2
                pred[task].setdefault(k, pred[task]["named"].copy())[v] = value
            keep = u & good
            pick = intercept(design(np.c_[state, add], keep))
            beta = fit(pick[keep], picked[keep].astype(float), 100)
            pred["pickup"].setdefault(k, np.zeros(n))[v] = expit(pick[v] @ beta)
    return pred


def main():
    z = setup()
    data = inputs(z)
    extra = features(z)
    valid = extra[0][:, 0] > 0
    free = ~z["carried"]
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    rows = []
    for s in ("strict", "teams", "maps", "clean"):
        forecast = run(z, s, data, *roles(z), *extra)
        np.savez(OUT / f"zinniaground-{s}-local.npz", e=z["t"]["e"], **{k: v["ground"] for k, v in forecast.items()})
        for task, truth in dict(win=z["y"], plant=data[2], end=data[3], pickup=extra[-1]).items():
            ids = np.flatnonzero(valid if task == "pickup" else free)
            early = ids[first(z["r"][ids], z["t"]["clock"][ids], -ids)]
            tests = [(k, "ground") for k in forecast[task] if k != "ground"]
            for scope, idx in (("free", ids), ("first", early)):
                evaluate(
                    rows,
                    s,
                    "release",
                    scope,
                    frame.iloc[idx].reset_index(drop=True),
                    truth[idx].astype(float),
                    {k: v[idx] for k, v in forecast[task].items()},
                    tests,
                    np.ones(len(idx)),
                    task=task,
                )
                if scope == "free":
                    print(
                        s,
                        task,
                        len(idx),
                        *[round(rows[-len(tests)][k], 7) for k in ("base", "score", "low", "high")],
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "zinniaground.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
