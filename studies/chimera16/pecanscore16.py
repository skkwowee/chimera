"""Pecan. Unconditional probability of a quiet second followed by danger.

All scores average over living players at each clock then over clocks.
For conditional scopes use clocks with any eligible actor. Calibration
pools living players in .1 bins. Hold predictions fixed, bootstrap whole
series. Development only. Prediction of T winning averages the player
heads within each side, then averages the two estimates.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from irokobank16 import BANK
from osiernet16 import path as previous
from pecanbank16 import FILE
from pecannet16 import DETAILS, MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def laws(v, live):
    q = v[..., 4:10]
    late = v[..., 4:22].reshape(*live.shape, 3, 6)[..., 3:].sum((2, 3))
    a = live.reshape(-1, 2, 5).sum(2)
    win = v[..., 31].reshape(-1, 2, 5).sum(2) / a
    return dict(
        clean=q[..., 3:].sum(2),
        dealt=q[..., 1] + q[..., 4],
        taken=q[..., 2] + q[..., 5],
        contact=q[..., [1, 2, 4, 5]].sum(2),
        held=q[..., 1],
        lost=q[..., 5],
        quiet=v[..., 0],
        late=late,
        death=late + v[..., 3],
        early=v[..., 3],
        trade=v[..., 29],
        kill=v[..., 28],
        win=0.5 * (win[:, 0] + 1 - win[:, 1]),
    )


def score(d, t, b, s, rows):
    r = t["r"]
    live = t["live"]
    x = np.arange(len(r))
    phase = b["phase"]
    fate = b["outcome"]
    q = phase == 0
    targets = t["targets"]
    y = dict(
        clean=(fate >= 3) & q,
        dealt=q & (fate % 3 == 1),
        taken=q & (fate % 3 == 2),
        contact=q & (fate % 3 != 0),
        held=q & (fate == 1),
        lost=q & (fate == 5),
        quiet=q,
        late=fate >= 3,
        death=(fate >= 3) | (phase == 3),
        early=phase == 3,
        trade=targets[..., 7],
        kill=targets[..., 4],
        win=t["won"],
    )
    step = t["heard"][:, :, 0].any(2)
    gun = t["heard"][:, :, 1].any(2)
    seen = t["state"][..., 9:11].any((2, 3))
    masks = dict(
        step=step & ~gun & ~seen & live,
        gun=gun & ~step & ~seen & live,
        sight=seen & live,
        five=live & live.all(1)[:, None],
        still=live & ~seen & ~t["action"].any(2),
    )
    loss = {}

    def add(key, p):
        cost = {}
        for goal, u in p.items():
            if key == "aux" and goal in ("win", "trade", "kill"):
                continue
            z = y[goal]
            assert u.shape == z.shape and u.min() > -1.0e-5 and u.max() <= 1.00001
            err = (u - z) ** 2
            if u.ndim == 2:
                assert not u[~live].any()
                if goal in ("clean", "contact", "late"):
                    for tag, mask in masks.items():
                        cost[(tag, goal)] = (err * mask).sum(1) / mask.sum(1).clip(min=1)
                err = (err * live).sum(1) / live.sum(1)
                a, z0 = u[live], z[live]
            else:
                a, z0 = u, z
            delta = np.bincount((a * 10).astype(int).clip(0, 9), a - z0)
            rows.append(
                dict(
                    split=s,
                    scope="cal",
                    model=key,
                    task=goal,
                    n=len(a),
                    forecast=a.mean(),
                    rate=z0.mean(),
                    ece=abs(delta).sum() / len(a),
                    nll=-np.log(np.where(z0 > 0, a, 1 - a).clip(1.0e-7, 1)).mean(),
                )
            )
            cost[("all", goal)] = err
        loss[key] = cost

    for key in MAIN + (TEST + DETAILS[1:] if s == "strict" else ()):
        with np.load(path(s, key)) as f:
            np.testing.assert_array_equal(t["r"], f["r"])
            v = f["pred"].astype(float)
        p = laws(v, live)
        add(key, p)
        if key == "full":
            add("direct", dict(clean=v[..., 22], late=v[..., 23], taken=v[..., 25], dealt=v[..., 26], death=v[..., 27]))
            add("backward", dict(clean=v[..., 23] * v[..., 24]))
            if s == "strict":
                np.savez(OUT / "pecanscore-local.npz", r=r, **p, direct=v[..., 22], backward=v[..., 23] * v[..., 24])
    with np.load(previous(s, "sequence")) as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        v = f["pred"].astype(float)
    add("osier", dict(late=v[:, 98:108], death=v[:, 77:87], win=v[:, 20]))
    if s == "strict":
        with np.load(OUT / "osierprice-local.npz") as f:
            np.testing.assert_array_equal(t["r"], f["r"])
            add("blend", dict(late=f["mix"] - f["mix_early"], death=f["mix"]))
    for name, idx in dict(all=x, **{k: x[m.any(1)] for k, m in masks.items()}).items():
        boot = bootstrap(d, r[idx])
        for ref, cost in loss.items():
            if ref == "full":
                continue
            if name != "all" and ref in TEST + DETAILS and ref not in ("silent", "wrong", "step", "gun", "old"):
                continue
            for (group, goal), err in cost.items():
                if group != name:
                    continue
                if goal in ("win", "kill", "trade") and ref == "aux":
                    continue
                a = err[idx]
                pred = loss["full"][(group, goal)][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        model="full",
                        ref=ref,
                        n=len(a),
                        base=a.mean(),
                        score=pred.mean(),
                        **boot(a - pred),
                    )
                )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(t["r"], b["r"])
    rows = []
    for s in SPLITS:
        score(d, t, b, s, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "pecanscore.csv", index=False, float_format="%.9f")
    print(table.query("scope=='all' and task=='clean' and ref=='direct'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
