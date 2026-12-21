"""Forecast the injured player's fate and round result from a shared view.

Use Birchview's injury updates. Fit early loss (1..32 ticks), then
loss conditional on still alive (33..128). Learn the probability
of a subsequent trade separately for each interval, then the chance
of winning in all five states. A conditional model trained on a subset
is applied to every held update. Sum over all states at inference.
Compare direct event regressions, a single normalized five-way outcome,
one shared trade rate across the two windows, and a regression on the
winner with no future inputs. The trade and team outcomes here use
Birchview definitions. No validation or confirmation data.

Support is the number of allies in position to aim at a remembered
contact with a clear map ray, whether they have a loaded item, their
alignment and their recent fire. Position uses the player's own wall
probes in the direction of travel. Other variants reverse forward motion,
remove extra support, or withhold new sound and fire counts. No claim of
perception or causal response. Standardization constants are fixed,
all normal equations are formed only from training demos for each fold.
Series bootstrap conditions on fits, repeated updates stay together.
"""

import numpy as np
import pandas as pd
from arborscore16 import pick
from history16 import OUT, development
from refugegrid16 import read
from shoalscore16 import checks
from zephyrgrid16 import FILE, SPLITS


def matrix(t):
    z = read()
    j = t["j"]
    e = t["e"]
    r = np.arange(len(j))
    hp = t["hp"] / 100
    a = t["age"] / 64
    g = t["friends"] - t["foes"]
    see = t["seen"]
    face = t["turn"] / 90
    dx = t["speed"] / 250
    old = t["memory"] / 32
    gap = np.exp(-t["gap"] / 500)
    current = z["x"][e, np.searchsorted(z["off"], t["age"])]
    friendly = (j[:, None] // 5 == np.arange(10) // 5) & (current[:, :, 5] > 0)
    own = current[r, j]
    np.testing.assert_array_equal(own[:, 5], t["hp"])
    left = (t["clock"] - z["start"][e]) / 6400
    health = (current[:, :, 5] * friendly).sum(1) / 100
    equip = (current[:, :, 7] * friendly).sum(1) / 5000
    count = t["friends"]
    np.testing.assert_array_equal(count, friendly.sum(1))
    sight = np.exp(-t["distance"] / 800)
    team = g + 0.4 * (health - count)
    base = np.c_[
        np.ones(len(r)),
        a,
        a * a,
        a == 0,
        j < 5,
        left,
        left**2,
        left * (j < 5),
        hp,
        hp**2,
        hp < 0.3,
        hp < 0.6,
        own[:, 6] / 100,
        own[:, 7] / 5000,
        own[:, 8].clip(0, 30) / 30,
        t["unchanged"],
        t["ready"],
        t["flash"],
        t["scope"],
        z["dmg"][e] / 100,
        t["stable"],
        count,
        t["foes"],
        g**2,
        health,
        equip,
        team.clip(-2, 2),
        (team < 0) * hp,
        team * (j < 5),
        team * left,
        t["helper_seen"],
        t["shared"],
        gap,
        t["helper_lock"],
        gap * hp,
        see,
        old,
        t["history"] / 5,
        t["prior_same"],
        t["was_seen"],
        t["cover"],
        t["past"],
        sight,
        sight * see,
        hp * see,
        see * team,
        t["cover"] * hp,
        dx,
        dx**2,
        dx < 0.15,
        dx * see,
        face,
        face < 0.04,
        face * see,
    ]
    pulse = np.c_[
        t["step32_j"],
        t["loud32_j"],
        t["step32"],
        t["loud32"],
        t["steps"],
        t["loud"],
        t["active"],
        t["earlier"],
        t["shots"],
        t["friend_fire"],
        t["active"] * see,
        t["active"] * hp,
        t["steps"] * dx,
        t["steps"] * face,
    ]
    watch = t["watch"]
    ready = t["open_ready"]
    aligned = np.exp(-t["nearest_angle"] / 12)
    reach = np.exp(-t["near_friend"] / 500)
    mates = np.c_[
        t["open_friends"],
        watch,
        t["blocked_watch"],
        ready,
        t["open_wide"],
        t["watching_i"],
        t["other_watch"],
        aligned,
        (watch > 0) * aligned,
        reach,
        ready * see,
        ready * hp,
        watch * see,
        watch * hp,
        ready * reach,
        watch * reach,
        aligned * reach,
    ]

    def move(k):
        x = t[k]
        return np.c_[x, x * see, x * dx, x * t["cover"], x * hp, x * gap]

    blocks = [base, pulse, mates, move("forward"), move("reverse")]
    x = np.column_stack(blocks)
    spec = np.split(np.arange(x.shape[1]), np.cumsum([v.shape[1] for v in blocks])[:-1])
    variants = {
        k: np.concatenate([spec[j] for j in l])
        for k, l in dict(
            core=[0], quiet=[0, 2, 3], alone=[0, 1, 3], still=[0, 1, 2], mirror=[0, 1, 2, 4], full=[0, 1, 2, 3]
        ).items()
    }
    assert np.isfinite(x).all()
    return x, variants


def targets(t):
    lost = t["lost"]
    code = np.where(lost, 1 + t["late"].astype(int) + 2 * t["trade"].astype(int), 0)
    y = np.eye(5)[code]
    w = t["win"]
    direct = np.column_stack([y, w, lost, t["late"], t["trade"], t["unpaid"], t["late_unpaid"]])
    groups = [
        (np.ones(len(w), bool), np.c_[direct, t["early"]]),
        (~t["early"], t["late"]),
        (lost, t["trade"]),
        (t["early"], t["trade"]),
        (t["late"], t["trade"]),
    ]
    groups.extend((code == i, w) for i in range(5))
    return direct, groups


def moments(g, x, groups):
    ids = [np.flatnonzero(g == j) for j in range(g.max() + 1)]
    bank = []
    for mask, y in groups:
        gram = []
        prod = []
        for ix in ids:
            k = ix[mask[ix]]
            u = x[k]
            gram.append(u.T @ u)
            prod.append(u.T @ y[k].astype(float).reshape(len(k), 1 if y.ndim == 1 else y.shape[1]))
        bank.append((np.stack(gram), np.stack(prod)))
    return bank


def compute(x, bank, forms, tr, te, g):
    held = te.any(0)[g]
    idx = np.flatnonzero(held)
    pred = {k: np.zeros((len(idx), 21)) for k in forms}
    for train, test in zip(tr, te, strict=True):
        assert not (train & test).any()
        loc = test[g[idx]]
        if not loc.any():
            continue
        data = [(m[train].sum(0), v[train].sum(0)) for m, v in bank]
        for key, cols in forms.items():
            ridge = np.eye(len(cols)) * 20
            ridge[0, 0] = 0
            coef = np.concatenate([np.linalg.solve(m[np.ix_(cols, cols)] + ridge, y[cols]) for m, y in data], 1)
            pred[key][loc] = (x[np.ix_(idx[loc], cols)] @ coef).clip(0.0001, 0.9999)
    assert (te.sum(0) <= 1).all() and all((a > 0).all() for a in pred.values())
    return idx, pred


def transform(a, key):
    value = a[:, 16:]
    early, late, shared, first, last = a[:, 11:16].T
    late = late * (1 - early)
    if key == "common":
        first = last = shared
    law = np.c_[1 - early - late, early * (1 - first), late * (1 - last), early * first, late * last]
    if key in ("flat", "direct"):
        law = a[:, :5] / a[:, :5].sum(1, keepdims=True)
    np.testing.assert_allclose(law.sum(1), 1, atol=1e-7)
    win = (law * value).sum(1)
    events = np.c_[1 - law[:, 0], law[:, [2, 4]].sum(1), law[:, 3:].sum(1), law[:, 1:3].sum(1), law[:, 2]]
    if key == "direct":
        win = a[:, 5]
        events = a[:, 6:11]
    return np.c_[law, win, events]


def loss(v, y):
    err = (v - y) ** 2
    return dict(
        fate=err[:, :5].sum(1),
        win=err[:, 5],
        lost=err[:, 6],
        late=err[:, 7],
        trade=err[:, 8],
        unpaid=err[:, 9],
        late_unpaid=err[:, 10],
    )


def main():
    with np.load(OUT / "birchview-local.npz") as f:
        t = dict(f)
    d = development()[0]
    x, forms = matrix(t)
    y, groups = targets(t)
    rows = []
    with np.load(FILE) as f:
        g = f["demo"][t["q"]]
        for key in ("r", "e", "i", "age"):
            np.testing.assert_array_equal(t[key], f[key][t["q"]])
        bank = moments(g, x, groups)
        for s in SPLITS:
            use = forms if s == "strict" else {k: forms[k] for k in ("full", "alone", "quiet")}
            idx, raw = compute(x, bank, use, f[s + "_train"], f[s + "_test"], g)
            p = {k: transform(v.copy(), k) for k, v in raw.items()}
            for key in ("common", "direct", "flat"):
                p[key] = transform(raw["full"].copy(), key)
            masks = {"all": np.ones(len(idx), bool)}
            if s == "strict":
                np.testing.assert_array_equal(idx, np.arange(len(y)))
                first = np.zeros(len(idx), bool)
                first[pick(t, masks["all"], np.zeros(len(idx)))] = True
                masks.update(first=first, watched=t["watch"] > 0)
                np.savez(OUT / "birchlife-local.npz", q=t["q"], **p)
            frame = d.iloc[t["r"][idx]].reset_index(drop=True)
            scores = {k: loss(v, y[idx]) for k, v in p.items()}
            pairs = [(k, "full") for k in p if k != "full"] + [("direct", "flat")]
            for name, m in masks.items():
                checks(rows, s, frame, name, scores, pairs, m, "clock")
            print(s, len(idx), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "birchlife.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
