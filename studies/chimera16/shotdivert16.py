"""After gunfire, does turning toward the shooter leave a player exposed to a different opponent?"""

import numpy as np
import pandas as pd
from competition16 import degrees
from forkmix16 import fit
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from social16 import peer_index


def design(d, h):
    live = h[:, -1, :, 5] > 0
    shot = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, -1].any(-1)
    start = h[:, -2]
    dist = np.linalg.norm(start[:, :, None, :3] - start[:, None, :, :3], axis=-1)
    enemy = live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    gun = enemy & shot[:, 2, None, :]
    r, i = np.where(live & gun.any(2) & (enemy.sum(2) >= 2))
    j = np.where(gun[r, i], dist[r, i], np.inf).argmin(1)
    rest = enemy[r, i] & (np.arange(10) != j[:, None])
    # Choose the rival closest to the listener's initial aim, before measuring turns.
    err = degrees(start)
    k = np.where(rest, err[r, i], np.inf).argmin(1)
    assert (j != k).all()
    p = peer_index(rest)[np.arange(len(r)), k]
    aim = degrees(h[:, -1])

    def pair(b):
        return np.c_[
            np.exp(-dist[r, i, b] / 900),
            np.exp(-err[r, i, b] / 30),
            np.exp(-err[r, b, i] / 30),
            np.exp(-aim[r, i, b] / 20),
            np.exp(-aim[r, b, i] / 20),
            view[r, -3:, i, b],
            view[r, -3:, b, i],
            hit[r, -2:, i, b] > 0,
            hit[r, -2:, b, i] > 0,
            rays[r, b, i],
            shot[r, -2:, b],
        ]

    def error(b):
        v = start[r, b, :2] - start[r, i, :2]
        angle = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        return abs((h[r, -4:, i, 3] - angle[:, None] + 180) % 360 - 180)

    src = error(j)
    rival = error(k)

    def move(t, b):
        turn = (src[:, t - 1] - src[:, t]) / 45
        away = (b[:, t] - b[:, t - 1]) / 45
        return np.c_[turn.clip(-1, 1), away.clip(-1, 1)]

    now = move(-1, rival)
    prior = move(-3, rival)

    def products(v):
        cost = np.minimum(v[:, 0], v[:, 1]).clip(0)
        return np.c_[cost, cost * rays[r, k, i], cost * view[r, -1, k, i], cost * np.exp(-aim[r, k, i] / 20)]

    base = np.c_[
        context(d, h)[0][r], i // 5, start[r, i, 5] / 100, h[r, -1, i, 5] / 100, shot[r, -2:, i], pair(j), pair(k)
    ]
    individual = np.c_[base, now, prior, abs(now), abs(prior)]
    fields = dict(
        base=base,
        single=individual,
        turn=np.c_[individual, products(now)],
        prior=np.c_[individual, products(prior)],
        peer=np.c_[individual, products(move(-1, error(p)))],
    )
    dmg = np.load(OUT / "outcomes-local.npz")["damage"]

    def later(a, b):
        z = dmg[r, a, b]
        return (z > 0) & (z <= 128)

    labels = dict(rival=later(k, i), source=later(j, i), reply=later(i, j))
    tags = dict(hidden=~view[r, -3:-1, i, j].any(1), open=rays[r, k, i], multiple=rest.sum(1) > 1)
    return r, i, fields, labels, tags, now


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, i, x, labels, tags, now = design(d, h)
    sub = r < n
    f = dev.iloc[r[sub]].reset_index(drop=True)
    rows = []
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        y = labels["rival"].astype(float)
        pred = {k: np.full(len(r), np.nan) for k in x}
        swing = np.full(len(r), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(r, tr)
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            for k, z in x.items():
                pred[k][b] = fit(z, y, a, b)
            z = np.c_[x["base"], y]
            win = abs(d.win.to_numpy()[r].astype(float) - i // 5)
            z[b, -1] = 1
            hi = fit(z, win, a, b)
            z[b, -1] = 0
            swing[b] = (hi - fit(z, win, a, b)) * np.where(i[b] < 5, 1, -1)
        assert np.isfinite(swing[sub]).all()
        for k in ("base", "single", "prior", "peer"):
            u, v = pred[k][sub], pred["turn"][sub]
            delta = np.bincount(r[sub], weights=(v - u) * swing[sub], minlength=n)
            for task, table, target, p, q in (
                ("damage", f, y[sub], u, v),
                ("win", dev, dev.win.to_numpy(), ref, (ref + 0.5 * delta).clip(0, 1)),
            ):
                w = weights(table)
                loss = (p - target) ** 2
                new = (q - target) ** 2
                rows.append(
                    dict(
                        split=split,
                        control=k,
                        task=task,
                        n=len(table),
                        positive=target.sum(),
                        baseline=w @ loss,
                        brier=w @ new,
                        ece=score(q, target, w)["ece"],
                        **interval(table, w, loss - new),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "shotdivert.csv", index=False)
    rows = []
    for group, mask in dict(all=sub, **tags).items():
        for cutoff in (5, 15, 30):
            turn = now[:, 0] >= cutoff / 45
            away = now[:, 1] >= cutoff / 45
            for name, sel in dict(both=turn & away, only=turn & ~away, other=~turn).items():
                m = sub & mask & sel
                rows.append(
                    dict(
                        group=group, cutoff=cutoff, action=name, n=m.sum(), **{k: v[m].sum() for k, v in labels.items()}
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "shotcost.csv", index=False)


if __name__ == "__main__":
    main()
