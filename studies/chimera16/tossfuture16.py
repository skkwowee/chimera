"""Subsequent motion and possession labels for living-carrier releases.

Label-only archive, keyed by demo, absolute tick and T slot. A player
can lose C4 again or plant before the sampled endpoint. Only current
and earlier observations can enter release-time forecasts.
"""

import numpy as np
import pandas as pd
from gaplivecache16 import DemoParser, sources
from history16 import OUT, development, load_forecasts

DELAY = np.array([0, 32, 64, 128, 320])


def extract(path, key):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    drops = np.load(OUT / "forkdrops_local" / (key + ".npy"))
    events = drops[drops[:, 3] == 0]
    rnd, age, who = events[:, :3].T
    start, stop = bounds[rnd - 1].T
    tick = start + age
    target = tick[:, None] + DELAY
    good = target < stop[:, None]
    cols = ["X", "Y", "Z", "yaw", "pitch", "health"]
    buf = np.zeros((len(tick), len(DELAY), 10, len(cols)), dtype="f")
    inv = np.zeros(buf.shape[:3], bool)
    if len(events):
        z = DemoParser(str(path)).parse_ticks(
            ["team_num", "inventory", *cols], ticks=np.unique(np.r_[start, target[good]]).tolist()
        )
        z = z[z.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        assert z.index.is_unique
        ids = []
        for s in start:
            a = z.loc[s]
            teams = [sorted(a.index[(a.team_num == t) & (a.health > 0)]) for t in (2, 3)]
            assert list(map(len, teams)) == [5, 5]
            ids.append(teams[0] + teams[1])
        i, j = np.where(good)
        frame = z.reindex(
            pd.MultiIndex.from_arrays([np.repeat(target[i, j], 10), np.asarray(ids, dtype=np.uint64)[i].ravel()])
        )
        buf[i, j] = frame[cols].fillna(0).to_numpy("f").reshape(-1, 10, len(cols))
        inv[i, j] = (
            frame.inventory.map(lambda q: isinstance(q, list) and "C4 Explosive" in q).to_numpy().reshape(-1, 10)
        )
        inv &= buf[:, :, :, 5] > 0
        assert not inv[:, :, 5:].any() and (inv.sum(2) <= 1).all()
    return dict(tick=tick, who=who, good=good, x=buf, carrier=inv, delays=DELAY)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    folder = OUT / "tossfuture_local"
    folder.mkdir(exist_ok=True)
    done = set()
    for path, name in sources():
        if name not in set(names):
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".npz")
        if not file.exists():
            result = extract(path, key)
            tmp = file.with_suffix(".building.npz")
            np.savez_compressed(tmp, **result)
            tmp.replace(file)
        done.add(name)
        if len(done) % 10 == 0:
            print("demos", len(done), flush=True)
    assert done == set(names)
    with np.load(OUT / "tossgrid-local.npz") as z:
        r, tick, who, x, wait, picker = [z[k] for k in ("r", "tick", "who", "x", "wait", "picker")]
    after = np.full((len(r), len(DELAY), 10, 6), np.nan, dtype="f")
    valid = np.zeros(after.shape[:2], bool)
    carriers = np.zeros(after.shape[:3], bool)
    events = names.iloc[r].to_numpy()
    for name in done:
        ii = np.flatnonzero(events == name)
        if not len(ii):
            continue
        with np.load(folder / (name.replace("/", "_") + ".npz")) as z:
            np.testing.assert_array_equal(z["delays"], DELAY)
            by = {(t, k): j for j, (t, k) in enumerate(zip(z["tick"], z["who"], strict=True))}
            index = [by[tick[a], who[a]] for a in ii]
            after[ii], valid[ii], carriers[ii] = z["x"][index], z["good"][index], z["carrier"][index]
    assert np.isfinite(after).all() and valid[:, 0].all()
    np.testing.assert_allclose(after[:, 0], x[:, -1, :, :6], atol=1e-4)
    assert not carriers[:, 0].any()
    assert not ((after[:, 1:, :, 5] > 0) & (after[:, :-1, :, 5] == 0)).any()
    assert not (carriers.any(2) & (wait[:, None] > DELAY)).any()
    # Some logs lack a pickup despite subsequent inventory possession. Retain these as diagnostics.
    unlogged = carriers.any(2) & (wait <= 0)[:, None]
    rows = []
    for split, ok in [("core", r < n), ("extra", r >= n)]:
        for k, t in enumerate(DELAY[1:], 1):
            arrived = ok & (wait > 0) & (wait <= t)
            holder = carriers[:, k]
            other = arrived & (picker != who)
            rows.append(
                dict(
                    split=split,
                    ticks=t,
                    n=ok.sum(),
                    active=(ok & valid[:, k]).sum(),
                    unlogged=(ok & unlogged[:, k]).sum(),
                    recovered=arrived.sum(),
                    teammate=other.sum(),
                    held=(ok & holder.any(1)).sum(),
                    first_still=(other & holder[np.arange(len(r)), picker]).sum(),
                )
            )
    np.savez_compressed(
        OUT / "tossfuture-local.npz", r=r, tick=tick, after=after, valid=valid, carrier=carriers, delays=DELAY
    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tossfuture.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
