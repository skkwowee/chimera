"""Collapse individual gun-death paths only after predicting C4 progression.

At +5s enumerate counts of the first two firearm losses and the C4
state, then a plant by 15s or continued preplant play. Cases ending
without a plant before 15s are already resolved. Targets are total
deaths by the exact plant tick or, on continuing branches, +15s.
A gun death after an early plant must not force a death at planting.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachgrid16 import MASK, grid
from history16 import OUT, development, load_forecasts
from replymix16 import load
from volleyfirst16 import folds

EARLY, INDEX = np.unique(group(MASK).astype(int), axis=0, return_inverse=True)
INDEX = INDEX.ravel()
assert EARLY.shape == (6, 2)
# 2 endpoints, 6 exchanges, 4 access labels
MODE, EX, ST = np.indices((2, 6, 4)).reshape(3, -1)
GUN = EARLY[EX]
MIN = GUN * (ST != 3)[:, None]


def actual(b, z):
    return 24 * z["plant"].astype(int) + INDEX[b["code"]] * 4 + b["state"]


def paths(split, r, mass):
    early = load("breachflow", split, r)["table"]
    late = load("passageflow", split, r)
    joint = mass[:, :, None] * early
    terms = late["full"][:, 2:]
    out = np.zeros((len(r), 2, 6, 4))
    for j in range(6):
        m = j == INDEX
        out[:, :, j] = (joint[:, m, :, None] * late["table"][:, m, :, :2]).sum(1).transpose(0, 2, 1)
    np.testing.assert_allclose(
        out.sum((2, 3)), (joint[:, :, :, None] * late["table"][:, :, :, :2]).sum((1, 2)), atol=1e-7
    )
    assert not out[:, 0, :, 3].any()
    return out.reshape(len(r), 48), terms


def build(g):
    n = len(g["r"])
    live = g["live"]
    h = g["health"] * live
    gear = g["gear"] * live
    dist = g["route"][:, 0]
    near = np.exp(-dist / 1000) * live
    move = g["step"][:, 0, -1] * live
    c = g["carrier"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        x = f["state"]
        see = x[:, :, 10] * x[:, :, 17]
        attack = x[:, :, 9] * x[:, :, 16]
        step = f["forward"][:, :, 0]
        open_side = f["side"][:, :, :2].max(2)
        opportunity = (x[:, :, 3] * x[:, :, 17]) * (see + 0.3 * open_side + 0.5 * step)
        threat = opportunity.reshape(n, 10, 5).max(2)
        rival = x[:, :, 0].reshape(n, 10, 5).max(2)
    count = group(live)
    sec = g["clock"] / 100

    # Identical axes for either team. Team 0 is T.
    def pool(x):
        return x.reshape(n, 2, -1).sum(2)

    def top(x):
        return x.reshape(n, 2, -1).max(2)

    late = np.exp((g["clock"] - 115) / 30)
    travel = (dist * c).sum(1)
    teams = [count, group(h), group(gear), group(near), top(near), group(near * (h + gear)), group(rival), top(rival)]

    def stack(parts):
        return np.stack(parts, axis=2)

    def paired(parts, sub):
        m = stack(parts)
        return np.concatenate([m, m[:, ::-1, :sub]], axis=2)

    shared = np.c_[sec, late, c.any(1), np.exp(-travel / 600), travel.clip(0, 4000) / 2000]
    base = np.concatenate(
        [
            np.broadcast_to(shared[:, None], (n, 2, shared.shape[1])),
            np.broadcast_to(np.arange(2)[None, :, None], (n, 2, 1)),
            paired(teams, len(teams)),
        ],
        axis=2,
    )
    feats = [
        group(threat),
        top(threat),
        pool(see),
        pool(attack),
        top(open_side),
        top(step),
        pool(x[:, :, 13]),
        pool(x[:, :, 24]),
        group(move),
        group(move * near),
        group(g["stride"][:, -1] * live),
    ]
    extra = paired(feats, 6)
    signals = g["signals"][:, 1]
    cues = stack([group(signals[:, :, k]) for k in range(6)] + [group(signals[:, :, k] * threat) for k in range(3)])
    return dict(base=base, view=extra, cues=cues)


def main():
    from commitjoint16 import data

    d = development()[0]
    dev = load_forecasts()[0]
    z = labels()
    g, _ = data()
    b = grid()
    r = z["r"]
    for o in [b, g]:
        np.testing.assert_array_equal(r, o["r"])
    x = build(g)
    assert all(np.isfinite(v).all() for v in x.values())
    np.savez(OUT / "tandemgrid-local.npz", r=r, **x)
    num = group(z["before"])
    loss = num - group(z["alive"])
    m = actual(b, z)
    valid = z["valid"]
    delta = loss - MIN[m]
    assert (delta[valid] >= 0).all()
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, _ = folds(d, r, len(dev), split)
        ix = r[use]
        mass = load("breachgrid", split, ix)
        full, term = paths(split, ix, mass["pressure"])
        other, _ = paths(split, ix, mass["attack"])
        alt = load("passageflow", split, ix)
        for key, v in [("full", full), ("attack", other)]:
            np.testing.assert_allclose(v.reshape(len(ix), 2, 24).sum(2), alt[key][:, :2], atol=1e-7)
            assert not v[(MIN[None] >= num[use, None]).any(2)].any()
        np.savez(
            OUT / f"tandemgrid-{split}-local.npz", r=ix, full=full, term=term, attack=other, end=alt["attack"][:, 2:]
        )
        for k, label in enumerate(["live", "plant"]):
            for j, name in enumerate(["all", "none", "one", "two", "early_plant"]):
                mask = valid & use & (z["plant"] == k)
                if j == 4:
                    mask &= b["state"] == 3
                elif j:
                    mask &= (GUN[m].sum(1) == j - 1) & (b["state"] != 3)
                if not mask.any():
                    continue
                more = delta[mask]
                total = loss[mask]
                rows.append(
                    dict(
                        split=split,
                        scope=label,
                        early=name,
                        n=mask.sum(),
                        lost_t=total[:, 0].mean(),
                        lost_ct=total[:, 1].mean(),
                        further=more.sum(1).mean(),
                        any_loss=(total.sum(1) > 0).mean(),
                        both=(total.min(1) > 0).mean(),
                        joint=(more.min(1) > 0).mean(),
                        product=(more > 0).mean(0).prod(),
                        before_plant=(total < GUN[m[mask]]).any(1).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tandemgrid.csv", index=False)
    print(df.query("split=='strict'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
