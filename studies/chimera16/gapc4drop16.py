"""Last observed carrier point for unheld preplant C4 in development.
A death on the current tick uses the immediately preceding carrier pose.
Other drops query the player one tick before the most recent recorded
drop. Reject if any later pickup through this tick invalidates the drop.
Fallback to last earlier sampled inventory with a living carrier in this
round. Age is seconds since the observed pose. C4 may have moved.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from inventory16 import DemoParser, sources


def extract(path, key, d, tick, need):
    starts = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][:, 0]
    log = np.load(OUT / "forkdrops_local" / (key + ".npy"))
    target = np.zeros(len(d), int)
    actor = np.full(len(d), -1)
    for j in np.flatnonzero(need):
        number = d["round"].iloc[j]
        s = starts[number - 1]
        e = log[(log[:, 0] == number) & (log[:, 1] + s <= tick[j])]
        if not len(e):
            continue
        last = e[e[:, 1] == e[:, 1].max()]
        if len(last) != 1:
            continue
        _, time, k, _, lag, _, sim, _ = last[0]
        if sim or time <= 0 or (lag > 0 and time + s + lag <= tick[j]):
            continue
        target[j] = s + time - 1
        actor[j] = k
    xyz = np.zeros((len(d), 3))
    if (actor >= 0).any():
        parser = DemoParser(str(path))
        cols = ["team_num", "health", "inventory", "X", "Y", "Z"]
        z = parser.parse_ticks(cols, ticks=np.unique(np.r_[starts, target[actor >= 0]]).tolist())
        z = z[(z.team_num == 2) & (z.health > 0)].set_index(["tick", "steamid"])
        for j in np.flatnonzero(actor >= 0):
            s = starts[d["round"].iloc[j] - 1]
            team = sorted(z.loc[s].index)
            assert len(team) == 5
            key2 = (target[j], team[actor[j]])
            if key2 not in z.index:
                continue
            state = z.loc[key2]
            if not isinstance(state.inventory, list) or "C4 Explosive" not in state.inventory:
                continue
            xyz[j] = state[["X", "Y", "Z"]].to_numpy(float)
    return xyz, target


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "gapcarrier-local.npz") as z:
        r, tick, c, plant = z["r"], z["tick"], z["carrier"], z["planted"]
    unheld = ~plant[:, 1] & ~c[:, 1].any(1)
    death = unheld & c[:, 0].any(1)
    prior = unheld & ~death
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        old = z["x"][:, -2, :, :3]
    xyz = np.zeros((len(r), 3))
    xyz[death] = old[death, c[death, 0].argmax(1)]
    source = np.zeros(len(r), int)
    source[death] = tick[death] - 1
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "gapc4drop_local"
    cache.mkdir(exist_ok=True)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero((names.iloc[r].to_numpy() == name) & prior)
        if not len(ix):
            continue
        key = name.replace("/", "_")
        file = cache / (key + ".npz")
        if not file.exists():
            pos, time = extract(path, key, d.iloc[r[ix]], tick[ix], prior[ix])
            np.savez_compressed(file, r=r[ix], tick=tick[ix], pos=pos, time=time)
        with np.load(file) as z:
            np.testing.assert_array_equal(z["r"], r[ix])
            np.testing.assert_array_equal(z["tick"], tick[ix])
            ok = np.isfinite(z["pos"]).all(1) & z["pos"].any(1)
            xyz[ix[ok]] = z["pos"][ok]
            source[ix[ok]] = z["time"][ok]
        done.add(name)
        if len(done) % 10 == 0:
            print(len(done), flush=True)
    assert done == set(names.iloc[r[prior]])
    drop = prior & (source > 0)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    for (series, demo, number), idx in d.groupby(["series", "demo", "round"]).indices.items():
        use = np.flatnonzero(prior & np.isin(r, idx))
        if not len(use):
            continue
        start = np.load(OUT / "smokecenters_local" / (f"{series}_{demo}.npz"))["rounds"][number - 1, 0]
        for j in use:
            keep = idx[d.seconds.to_numpy()[idx] * 64 + start <= tick[j]]
            q, s, k = np.where(inv[keep, :, :5, 0] > 0)
            time = start + d.seconds.to_numpy()[keep[q]] * 64 - 32 * (16 - s)
            if len(time) and time.max() > source[j]:
                z = time.argmax()
                xyz[j] = h[keep[q[z]], s[z], k[z], :3]
                source[j] = time[z]
                drop[j] = False
    available = source > 0
    age = np.where(available, (tick - source) / 64, 0)
    assert (available <= unheld).all() and np.isfinite(xyz).all() and (age >= 0).all()
    records = []
    for split, mask in [("scored", r < n), ("extra", r >= n)]:
        ok = mask & available & prior
        records.append(
            dict(
                split=split,
                unheld=(mask & unheld).sum(),
                death=(mask & death).sum(),
                prior=(mask & prior).sum(),
                drop=(mask & drop).sum(),
                fallback=(ok & ~drop).sum(),
                missing=(mask & prior & ~available).sum(),
                median_age=np.median(age[ok]),
                over10s=(ok & (age > 10)).sum(),
            )
        )
    table = pd.DataFrame(records)
    print(table.to_string(index=False))
    np.savez_compressed(OUT / "gapc4drop-local.npz", r=r, xyz=xyz, available=available, age=age, death=death, drop=drop)
    table.to_csv(OUT / "gapc4drop.csv", index=False)


if __name__ == "__main__":
    main()
