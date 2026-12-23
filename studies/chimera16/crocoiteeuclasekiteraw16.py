"""All development C4 pickups after the opening second. No future eligibility."""

import numpy as np
import pandas as pd
from crocoitefeedraw16 import FIELDS, ROOT, DemoParser, tasks
from history16 import DEST, OUT, development

FILE = OUT / "crocoiteeuclasekiteraw-local.npz"
OFF = np.array([-32, -16, -1, 0, 16, 32, 64, 128])


def extract(path, file, rows):
    with np.load(OUT / "smokecenters_local" / file.name) as f:
        bounds = f["rounds"]
    plant = np.load(DEST / "clock_local" / (file.stem + ".npy"))[:, 0]
    parser = DemoParser(str(path))
    pickup = parser.parse_event("bomb_pickup")
    if not len(pickup):
        return {}
    stamp = pickup.tick.to_numpy(int)
    player = pickup.user_steamid.fillna(0).to_numpy(np.uint64)
    with np.load(ROOT.parent / "crocoiteeuclasegaledrop" / file.name) as f:
        drop = f["bomb_dropped"]
        np.testing.assert_array_equal(np.sort(stamp), f["bomb_pickup"][:, 0])
    parts = []
    for r, num in zip(rows.drop_duplicates("round").index, rows.drop_duplicates("round")["round"], strict=True):
        start, end = bounds[int(num) - 1]
        plant_tick = int(start + np.nan_to_num(plant[int(num) - 1], nan=1e7, posinf=1e7))
        for u in np.flatnonzero((stamp >= start + 64) & (stamp < plant_tick) & (stamp <= end)):
            t = stamp[u]
            last = drop[(drop[:, 0] >= start) & (drop[:, 0] <= t)]
            if not len(last):
                continue
            parts.append((r, start, t, end, plant_tick, u, int(last[-1, 0])))
    if not parts:
        return {}
    r, start, t, end, plant_tick, u, drop_tick = np.array(parts, dtype=int).T
    ticks = t[:, None] + OFF
    valid = ticks <= end[:, None]
    roster = parser.parse_ticks(
        ["team_num", "inventory", *FIELDS], ticks=np.unique(np.r_[start, ticks[valid]]).tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
    assert roster.index.is_unique
    lookup = {}
    for first in np.unique(start):
        a = roster.loc[first]
        order = [sorted(a.index[(a.team_num == side) & (a.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        lookup[first] = order[0] + order[1]
    ids = np.asarray([lookup[v] for v in start], np.uint64)
    match = ids == player[u, None]
    w = np.where(match.any(1), match.argmax(1), -1)
    index = pd.MultiIndex.from_arrays([np.repeat(ticks.ravel(), 10), np.repeat(ids, len(OFF), axis=0).ravel()])
    state = roster.reindex(index)
    x = state[FIELDS].fillna(0).to_numpy("f").reshape(len(t), len(OFF), 10, -1)
    x[~valid] = 0
    carrier = np.array([isinstance(v, list) and "C4 Explosive" in v for v in state.inventory]).reshape(
        len(t), len(OFF), 10
    )
    carrier &= x[:, :, :, 5] > 0
    return dict(r=r, start=start, t=t, end=end, plant=plant_tick, w=w, drop=drop_tick, x=x, carrier=carrier)


def main():
    d = development()[0]
    folder = ROOT.parent / "crocoiteeuclasekite"
    folder.mkdir(exist_ok=True)
    parts = []
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    for i, ((name, rows), (path, file, _)) in enumerate(zip(groups.items(), tasks(), strict=True)):
        assert file.stem == name.replace("/", "_")
        cache = folder / file.name
        if not cache.exists():
            part = extract(path, file, d.iloc[rows].copy().set_axis(rows))
            temp = cache.with_suffix(".tmp.npz")
            np.savez(temp, **part)
            temp.replace(cache)
        with np.load(cache) as f:
            if len(f):
                parts.append(dict(f))
        print(i, flush=True)
    a = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    # Earlier local extracts repeated events for every historical snapshot.
    canonical = d.groupby(["series", "demo", "round"]).head(1).index
    select = np.isin(a["r"], canonical)
    a = {k: v[select] for k, v in a.items()}
    assert len(np.unique(np.c_[a["r"], a["t"], a["w"]], axis=0)) == len(a["r"])
    x = a["x"][:, 3]
    alive = x[:, :, 5] > 0
    w = a["w"]
    good = (w >= 0) & (w < 5) & a["carrier"][np.arange(len(w)), 3, w] & alive[:, 5:].any(1)
    print(len(w), good.sum(), len(np.unique(a["r"][good])), (a["carrier"][:, 2].any(1) & good).sum())
    np.savez(FILE, **{k: v[good] for k, v in a.items()})


if __name__ == "__main__":
    main()
