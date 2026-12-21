"""Integrate focal and concurrent casualties to forecast round outcome.

At injury use current inventory, static objective routes, position,
sight, utility and aim for all players. Project both injury participants'
survival one second ahead and the first 3s gun casualty between two
different players outside the pair. The 12 combinations use conditional
independence between fights given the measured state. Each projection
can be removed or its direction reversed. Ties in the other fight count
as no unique casualty. Only training labels enter the return surface.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from history16 import OUT, development, load_forecasts
from rippleaway16 import design, prepare
from ripplegrid16 import read
from ripplepath16 import SPLITS, designs, load, paired, pred, report
from scipy.special import expit
from volleyfirst16 import folds


def extra(t):
    with np.load(OUT / "ripplekit-local.npz") as f:
        kit = f["kit"]
        dist = f["dist"][:, :, :, 0].astype(float)
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(f[k], t[k])
    x = t["now"]
    carrier = kit[:, :, 0] > 0
    active = kit[:, :, 12]
    live = x[:, :, 5] > 0
    own = t["own"]

    def total(v):
        return np.c_[(v * live * own).sum(1), (v * live * ~own).sum(1)]

    ready = (active >= 4) & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    role = [
        total(ready),
        total(kit[:, :, 6]),
        total(kit[:, :, 7:10].sum(2)),
        total(kit[:, :, 1]),
        total(kit[:, :, 2]),
        total(kit[:, :, 10]),
        total(kit[:, :, 11]),
    ]
    q = np.arange(len(x))
    for p in [t["j"], t["i"]]:
        role.extend([(active[q, p, None] == np.arange(1, 7)), ready[q, p], kit[q, p, 11], carrier[q, p]])
    # Pressure towards each site and time left to reach it with C4.
    # Without a current carrier only player access is estimated.
    access = np.exp(-dist / 1200) * live[:, None]
    edge = access[:, 0] - access[:, 1]
    attack = edge[:, :5].sum(1)
    defend = edge[:, 5:].sum(1)
    held = carrier.any(1)
    length = (dist * carrier[:, None]).sum(2)
    preference = np.tanh(2 * attack + (length[:, 1] - length[:, 0]) / 1600)
    left = 115 - (t["tick"] - t["start"]) / 64
    urgent = 3 * np.exp(-left.clip(min=0) / 30)
    deny = expit((3.2 + length.min(1) / 220 - left) / 2) * held
    sign = np.where(t["j"] < 5, 1, -1)
    place = np.c_[
        sign * urgent * preference * (attack - defend),
        sign * urgent * length.min(1) / 2000,
        sign * deny * 3,
        sign * ~held,
        sign * urgent * ~held,
        sign * access[:, :, :5].max((1, 2)),
    ]
    return np.column_stack(role), place


def marginal(x, y, a, b):
    area = (x - x[a].mean(0)) / x[a].std(0).clip(min=0.12)
    p = pred(area, y > 0, a, b, 0.018)
    # Use actual other-fight direction only on training incidents.
    q = pred(area, y == 2, a & (y > 0), b, 0.018)
    return np.c_[1 - p, p * (1 - q), p * q]


def recover(x, y, local, other, count, a, b):
    def augment(z, p, q, c):
        lost = np.column_stack([p % 2 + (q == 2), p // 2 + (q == 1)])
        alive = c - lost
        balance = (alive[:, 0] - alive[:, 1]) * 5 / alive.sum(1).clip(min=1)
        return np.c_[z, 2 * np.eye(4)[p], 2 * np.eye(3)[q], balance, (alive <= 0) * 3]

    train = augment(x[a], local[a], other[a], count[a])
    fit = fitlog(train, y[a], 0.08)
    # Construct the return surface before assigning any test probabilities.
    h = np.arange(12)
    sel = np.flatnonzero(b)
    v = augment(
        np.repeat(x[sel], 12, axis=0),
        np.tile(h // 3, len(sel)),
        np.tile(h % 3, len(sel)),
        np.repeat(count[sel], 12, axis=0),
    )
    return fit.predict_proba(v)[:, 1].reshape(len(sel), 4, 3)


def path(split):
    return OUT / f"ripplejoint-{split}-local.npz"


def fit(split, d, n, t):
    tab = load(split, t)
    z = prepare(d)
    for key in ["r", "tick", "i", "j"]:
        np.testing.assert_array_equal(t[key], z[key])
    forms, _ = design(z)
    y = t["win"]
    r = t["r"]
    kit, place = extra(t)
    basic = designs(t)
    duel = np.column_stack([basic["raw"], kit])
    # Keep all role/terrain information available to the direct model.
    added = forms["full"][:, forms["local"].shape[1] :]
    central = np.c_[basic["direct"], 0.25 * kit, place, 0.25 * forms["local"][:, -6:]]
    direct = np.c_[central, 0.25 * added]
    paired_loss = t["pair"] <= 64
    local = paired_loss @ np.array([1, 2])
    other = z["after"][:, 0, 2] + 1
    use, groups = folds(d, r, n, split)
    np.testing.assert_array_equal(use, tab["use"])
    possible = (t["count"] >= 2).all(1)
    assert possible[other > 0].all()
    out = {
        k: np.full(len(y), np.nan)
        for k in ["central", "direct", "lighter", "focal", "elsewhere", "both", "flip", "basic"]
    }
    pair = np.full((len(y), 4), np.nan)
    away = np.full((len(y), 3), np.nan)
    mesh = np.full((len(y), 4, 3), np.nan)
    for m, (a, b) in enumerate(groups):
        out["central"][b] = pred(central, y, a, b)
        out["direct"][b] = pred(direct, y, a, b)
        light = np.c_[
            basic["state"], 0.11 * basic["raw"][:, basic["state"].shape[1] :], 0.11 * kit, place, 0.11 * added
        ]
        out["lighter"][b] = pred(light, y, a, b)
        p = paired(duel, paired_loss, a, b)
        q = marginal(forms["full"], other, a, b)
        q[~possible[b]] = [1, 0, 0]
        pair[b] = p
        away[b] = q
        # Separate models integrate out unobserved branches using only
        # impact features. A missing branch has a constant zero category.
        none = np.zeros(len(y), int)
        amount = t["count"]
        grid = recover(direct, y, local, other, amount, a, b)
        mesh[b] = grid

        def evaluate(p, q, grid=grid):
            return np.einsum("np,nq,npq->n", p, q, grid)

        out["both"][b] = evaluate(p, q)
        out["flip"][b] = evaluate(p, q[:, [0, 2, 1]])
        out["basic"][b] = evaluate(tab["joint"][b], q)
        out["focal"][b] = (p * recover(direct, y, local, none, amount, a, b)[:, :, 0]).sum(1)
        out["elsewhere"][b] = (q * recover(direct, y, none, other, amount, a, b)[:, 0]).sum(1)
        if m % 15 == 0:
            print(split, m, len(groups), flush=True)
    for name, u in out.items():
        np.testing.assert_array_equal(np.isfinite(u), use)
        print(name, ((u[use] - y[use]) ** 2).mean(), flush=True)
    np.testing.assert_allclose(pair[use].sum(1), 1)
    np.testing.assert_allclose(away[use].sum(1), 1)
    np.savez(path(split), r=r, tick=t["tick"], use=use, grid=mesh, pair=pair, away=away, other=other, **out)


def fetch(split, t):
    with np.load(path(split)) as f:
        z = dict(f)
    for k in ["r", "tick"]:
        np.testing.assert_array_equal(t[k], z[k])
    return z


def score(d, t):
    rows = []
    for split in SPLITS:
        tab = fetch(split, t)
        use = tab["use"]
        r = t["r"][use]
        z = {k: v[use] for k, v in tab.items()}
        old = load(split, t)
        z["prior"] = (old["joint"][use] * old["direct_value"][use]).sum(1)
        z["old"] = old["joint"][use]
        truth = np.eye(4)[(t["pair"][use] <= 64) @ np.array([1, 2])]
        report(rows, d, r, split, "loss", truth, z, [("old", "pair")])
        report(
            rows,
            d,
            r,
            split,
            "win",
            t["win"][use],
            z,
            [
                ("central", "direct"),
                ("direct", "focal"),
                ("direct", "elsewhere"),
                ("direct", "both"),
                ("lighter", "both"),
                ("focal", "both"),
                ("elsewhere", "both"),
                ("flip", "both"),
                ("basic", "both"),
                ("prior", "both"),
            ],
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ripplejoint.csv", index=False)
    print(
        table.query("split=='strict'")[["task", "ref", "model", "base", "brier", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    d = development()[0]
    t = read()
    n = len(load_forecasts()[0])
    if args.split:
        fit(args.split, d, n, t)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, d, n, t)
    score(d, t)


if __name__ == "__main__":
    main()
