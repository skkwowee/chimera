"""As-of-death bomb state on all sampled development window openers.
Current player inventories are looked up by round-start steamid order.
Clock and coordinates use bomb_planted tick and planter XYZ through the
opening tick only. Euclidean distance to planter is not a route or exact
C4 entity coordinate. Use --refresh to re-read kit data. No planted location is exposed before the plant.
"""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from kits16 import KIT, DemoParser, sources


def inventory(path, rows, start, tick, hp):
    roster = DemoParser(str(path)).parse_ticks(
        ["team_num", "health", KIT], ticks=np.unique(np.r_[start, tick]).tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    kits = np.zeros(hp.shape, bool)
    for ix in rows.groupby("round").indices.values():
        first = roster.loc[start[ix[0]]]
        ids = [slot for side in (2, 3) for slot in sorted(first.index[(first.team_num == side) & (first.health > 0)])]
        assert len(ids) == 10 and len(set(ids)) == 10
        state = roster.reindex(pd.MultiIndex.from_product([tick[ix], ids]))
        np.testing.assert_array_equal(state.health.fillna(0).to_numpy().reshape(-1, 10), hp[ix])
        live = state.health > 0
        assert state.loc[live, KIT].isin([True, False]).all()
        kits[ix] = state[KIT].where(live, False).to_numpy(dtype=bool).reshape(-1, 10)
    assert not kits[:, :5].any()
    return kits


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "gaplivecache-local.npz") as z:
        r, tick, x = z["r"], z["tick"], z["x"][:, -1]
    assert (np.diff(r) > 0).all()
    data = d.iloc[r].reset_index(drop=True)
    names = data.series.astype(str) + "/" + data.demo
    start = np.zeros(len(r), int)
    planted = np.zeros(len(r), bool)
    xyz = np.zeros((len(r), 3), float)
    age = np.zeros(len(r), float)
    for name, ix in names.groupby(names).indices.items():
        key = name.replace("/", "_")
        number = data["round"].to_numpy()[ix] - 1
        start[ix] = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][number, 0]
        event = np.load(DEST / "clock_local" / (key + ".npy"))[number]
        delta = tick[ix] - start[ix] - event[:, 0]
        present = (delta >= 0) & np.isfinite(delta)
        assert np.isfinite(event[present]).all()
        planted[ix] = present
        age[ix[present]] = delta[present] / 64
        xyz[ix[present]] = event[present, 1:]
    assert (
        (tick - start - data.seconds.to_numpy() * 64 > 0) & (tick - start - data.seconds.to_numpy() * 64 <= 192)
    ).all()
    hp = x[:, :, 5]
    live = hp > 0
    defusing = (x[:, :, 12] > 0) & live
    flag = x[:, :, 13].max(1) > 0
    print("plant events, flagged, differences", planted.sum(), flag.sum(), (flag != planted).sum(), flush=True)
    assert not defusing[:, :5].any()
    assert not defusing[~planted].any()
    dist = np.linalg.norm(x[:, :, :3] - xyz[:, None], axis=2)
    dist[~(planted[:, None] & live)] = 0
    assert np.array_equal(flag, planted)
    cache = OUT / "gapbombclock-local.npz"
    reuse = cache.exists() and "--refresh" not in sys.argv
    if reuse:
        with np.load(cache) as z:
            for key, value in dict(
                r=r, tick=tick, planted=planted, age=age, dist=dist, xyz=xyz, defusing=defusing
            ).items():
                np.testing.assert_array_equal(z[key], value)
            kit = z["kit"]
    else:
        kit = np.zeros_like(live)
        done = set()
        for path, name in sources():
            ix = np.flatnonzero(names == name)
            if not len(ix):
                continue
            assert name not in done
            kit[ix] = inventory(path, data.iloc[ix], start[ix], tick[ix], hp[ix])
            done.add(name)
            if len(done) % 5 == 0:
                print(len(done), names.nunique(), flush=True)
        assert done == set(names) and kit.any()
    assert kit.shape == live.shape and kit.dtype == bool and not kit[:, :5].any()
    assert np.isfinite(dist).all() and not kit[~live].any()
    rows = []
    old = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, -1].astype(bool) & live
    for split, keep in [("scored", r < n), ("extra", r >= n)]:
        post = keep & planted
        rows.append(
            dict(
                split=split,
                n=keep.sum(),
                planted=post.sum(),
                plant_flag_disagreement=(keep & (flag != planted)).sum(),
                age_min=age[post].min(),
                age_max=age[post].max(),
                new_plant=(post & (h[r, -1, 0, 13] == 0)).sum(),
                kit_holders=kit[keep].sum(),
                kit_changes=(kit[keep] != old[keep]).sum(),
                gained=(kit[keep] & ~old[keep]).sum(),
                lost=(~kit[keep] & old[keep]).sum(),
                post_kit=kit[post].any(1).sum(),
                defusing=defusing[post].any(1).sum(),
                defusing_kit=(defusing[post] & kit[post]).any(1).sum(),
            )
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False), flush=True)
    if not reuse:
        np.savez_compressed(
            cache, r=r, tick=tick, planted=planted, age=age, xyz=xyz, dist=dist, kit=kit, defusing=defusing
        )
    out.to_csv(OUT / "gapbombclock.csv", index=False)


if __name__ == "__main__":
    main()
