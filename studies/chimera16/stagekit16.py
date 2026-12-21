"""Does the item in hand anticipate a five-second advance from near rest?

Player-level test, before plant, prior one-second 3D stride under 60
units and enough route remaining. Keep endpoints absent or dead as
negatives. Use the same event, team and map exclusions as commitstrict.
Equipment observations stop at cutoff. Inventory loss is a proxy.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from commitwave16 import binary, data, player
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts


def kit(g):
    r = g["r"]
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -5:, :, 1:6]
    hand = ready[..., 0]

    def frame(a):
        item = hand[:, a]
        old = hand[:, a - 2]
        loss = inv[:, a - 2] > inv[:, a]
        return (
            np.stack(
                [
                    item == 1,
                    item == 2,
                    item == 3,
                    item == 4,
                    ready[:, a, :, 2] == 1,
                    (item == 1) & (old != 1),
                    (item >= 4) & (old == 1),
                    (item >= 4) & (old == 2),
                    loss[..., 0],
                    loss[..., 1],
                    loss[..., 2:].any(-1),
                ],
                -1,
            )
            * g["live"][..., None]
        )

    return frame(-1), frame(-3)


def still(g):
    return g["live"] & (g["stride"][:, -2:].sum(1) * 125 < 60)


def study(d, n, g, t, side):
    i, j, room, forms = player(g, side)
    mask = room & still(g)[i, j]
    i, j = i[mask], j[mask]
    r = t["r"]
    y = t["aim"][i, j].astype(int)
    x = forms["full"][mask].astype(float)
    now, lag = kit(g)
    team = now.reshape(len(r), 2, 5, -1).sum(2)[i, side]
    peer = g["peer"][i, j]
    own = now[i, j]
    # Give every assignment test identical current team totals.
    pool = np.c_[x, team]
    designs = dict(
        base=x,
        team=pool,
        own=np.c_[pool, own],
        peer=np.c_[pool, now[i, peer]],
        lag=np.c_[pool, lag[i, j]],
        hand=np.c_[pool, own[:, :5]],
    )
    pred = {k: np.zeros(len(y)) for k in designs}
    seen = np.zeros(len(y), bool)
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        fit, test = a[i], b[i]
        assert not seen[test].any()
        seen[test] = True
        if not test.any():
            continue
        for k, v in designs.items():
            pred[k][test] = binary(v[fit], y[fit], v[test])
        if it % 20 == 0:
            print(side, it, seen.sum(), len(y), flush=True)
    assert seen.all()
    np.savez(OUT / f"stagekit-{side}-local.npz", i=i, j=j, y=y, **pred)
    masks = dict(
        all=r[i] >= 0,
        core=r[i] < n,
        extra=r[i] >= n,
        knife=own[:, 0],
        utility=own[:, 1],
        drew=own[:, 5],
        lost=own[:, 8:].any(1),
        covered=~t["missing"][i],
        other=peer != j,
    )
    rows = []
    for scope, m in masks.items():
        f = d.iloc[r[i[m]]]
        w = np.ones(m.sum()) / m.sum()
        for k, ref in [
            ("team", "base"),
            ("own", "base"),
            ("own", "team"),
            ("own", "peer"),
            ("own", "lag"),
            ("own", "hand"),
        ]:
            p = pred[k][m]
            q = pred[ref][m]
            v = (q - y[m]) ** 2 - (p - y[m]) ** 2
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    scope=scope,
                    model=k,
                    ref=ref,
                    n=m.sum(),
                    hits=y[m].sum(),
                    rate=y[m].mean(),
                    forecast=p.mean(),
                    reference=q.mean(),
                    brier=((p - y[m]) ** 2).mean(),
                    gain=v.mean(),
                    **compare(f, v, w),
                )
            )
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    g, t = data()
    rows = [row for s in (0, 1) for row in study(d, n, g, t, s)]
    pd.DataFrame(rows).to_csv(OUT / "stagekit.csv", index=False)


if __name__ == "__main__":
    main()
