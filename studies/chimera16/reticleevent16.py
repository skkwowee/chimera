"""First exchange process on the pair responsible for the first gun death.

Future labels only. Within the first five seconds identify the first
shot by either player, first firearm damage between them and who gets
the kill. The first shot might be aimed at a different player. Share
simultaneous shot or damage labels equally in the component fits.
Keep clocks without a gun death when scoring unconditional outcomes.
"""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from volleygrid16 import read


def events(d, r):
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 2] >= 0) & (log[:, 4] == 1)]
    shots = np.full((len(d), 10), 321, dtype=np.int16)
    hurt = np.full((len(d), 10, 10), 321, dtype=np.int16)
    for name, u in d.groupby(d.series.astype(str) + "_" + d.demo).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
        for rnd, k in d.iloc[u].groupby("round").indices.items():
            ix = u[k]
            now = bounds[rnd - 1, 0] + d.seconds.to_numpy()[ix] * 64
            lo, hi = np.searchsorted(log[:, 0], [ix.min(), ix.min() + 1])
            hit = log[lo:hi]
            dt = hit[:, 1] - now[:, None]
            q, a = np.where((dt > 0) & (dt <= 320))
            who, to, kind = hit[a, 2], hit[a, 3], hit[a, 5]
            take = kind == 2
            np.minimum.at(shots, (ix[q[take]], who[take]), dt[q[take], a[take]])
            take = (log[lo:hi][a, 6] > 0) & (kind == 0) & (to >= 0) & (who // 5 != to // 5)
            np.minimum.at(hurt, (ix[q[take]], who[take], to[take]), dt[q[take], a[take]])
    ref = np.load(OUT / "nextfire-local.npy")
    np.testing.assert_array_equal(np.where(shots <= 192, shots, 0), ref)
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(np.minimum(hurt[r][:, I, J], 193), f["time"])
    return shots[r], hurt[r][:, I, J]


def data():
    with np.load(OUT / "reticleevent-local.npz") as f:
        return dict(f)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    shots, hurt = events(d, r)
    eligible = (t["k"] >= 0) & ~t["alt"]
    ix = np.arange(len(r))
    key = t["k"].clip(min=0)
    pair = np.where(I[key] < 5, key, J[key] * 5 + I[key] % 5)
    reverse = J[pair] * 5 + I[pair]
    assert (I[pair] < 5).all()
    left, right = shots[ix, I[pair]], shots[ix, J[pair]]
    a, b = hurt[ix, pair], hurt[ix, reverse]
    first = np.minimum(left, right)
    damage = np.minimum(a, b)
    mis = eligible & (damage > t["lead"])
    print("gun kill without damage", mis.sum(), np.c_[ix[mis], key[mis], damage[mis], t["lead"][mis]][:15])
    assert mis.sum() == 2
    # Count the gun death itself as the last possible hit for the two missing records.
    a = np.where((I[key] < 5) & mis, np.minimum(a, t["lead"]), a)
    b = np.where((I[key] >= 5) & mis, np.minimum(b, t["lead"]), b)
    damage = np.minimum(a, b)

    def direction(x, y):
        return (x < y).astype(float) + 0.5 * (x == y)

    kill = (I[key] < 5).astype(float)
    hit = direction(a, b)
    fire = direction(left, right)
    fired = first <= damage
    # Missing or late weapon_fire messages enter the unresolved branch.
    fire = np.where(fired, fire, 0.5)
    np.savez(
        OUT / "reticleevent-local.npz",
        r=r,
        known=eligible,
        pair=pair,
        kill=kill,
        hit=hit,
        fire=fire,
        first=first,
        damage=damage,
        lead=t["lead"],
        shots=shots,
        hurt=hurt,
    )
    rows = []
    for name, mask in dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        fast=t["lead"] <= 32,
        late=t["lead"] >= 64,
        instant=t["lead"] == damage,
        extended=t["lead"] >= damage + 16,
        switched=(hit != kill) & (hit != 0.5),
    ).items():
        sel = eligible & mask

        def match(y, z, sel=sel):
            valid = sel & (y != 0.5) & (z != 0.5)
            return (y[valid] == z[valid]).mean() if valid.any() else np.nan

        rows.append(
            dict(
                scope=name,
                n=sel.sum(),
                imputed=(sel & mis).sum(),
                unseen_fire=(sel & ~fired).sum(),
                fire_tie=(sel & (fire == 0.5)).sum(),
                hit_tie=(sel & (hit == 0.5)).sum(),
                instant=(sel & (damage == t["lead"])).sum(),
                fire_hit=match(fire, hit),
                fire_kill=match(fire, kill),
                hit_kill=match(hit, kill),
                flip=(sel & (hit != kill) & (hit != 0.5)).sum(),
                lead=np.median(t["lead"][sel]) / 64,
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reticleevent.csv", index=False)
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
