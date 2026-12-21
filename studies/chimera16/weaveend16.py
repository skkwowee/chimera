"""End-of-round HP for injury windows shorter than three seconds."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development
from inventory16 import DemoParser, sources
from ripplegrid16 import read


def sample(path, z, use):
    demo = DemoParser(str(path))
    s = z["start"][use]
    end = z["tick"][use] + z["remaining"][use]
    f = demo.parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[s, end]).tolist())
    f = f[f.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    ids = {}
    for start in np.unique(s):
        a = f.loc[start]
        team = [sorted(a.index[(a.team_num == side) & (a.health > 0)]) for side in [2, 3]]
        assert list(map(len, team)) == [5, 5]
        ids[start] = team[0] + team[1]
    players = np.array([ids[k] for k in s], np.uint64)
    h = f.reindex(pd.MultiIndex.from_arrays([np.repeat(end, 10), players.ravel()]))
    return h.health.fillna(0).to_numpy().reshape(-1, 10).astype(int)


def main():
    d = development()[0]
    t = read()
    short = t["remaining"] < 192
    frame = d.iloc[t["r"]]
    key = (frame.series.astype(str) + "/" + frame.demo).to_numpy()
    paths = {name: p for p, name in sources() if name in set(key[short])}
    assert len(paths) == len(set(key[short]))
    folder = OUT / "weaveend_local"
    folder.mkdir(exist_ok=True)
    part = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--part" else None
    result = np.zeros_like(t["lag"])
    for k, name in enumerate(sorted(paths)):
        if part is not None and k % 2 != part:
            continue
        ix = np.flatnonzero((key == name) & short)
        f = folder / (name.replace("/", "_") + ".npz")
        if not f.exists():
            hp = sample(paths[name], t, ix)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, hp=hp, ix=ix, tick=t["tick"][ix])
            tmp.replace(f)
            print(k, len(ix), flush=True)
        with np.load(f) as v:
            np.testing.assert_array_equal(ix, v["ix"])
            np.testing.assert_array_equal(t["tick"][ix], v["tick"])
            result[ix] = v["hp"]
    if part is not None:
        return
    live = t["now"][:, :, 5] > 0
    mismatch = short[:, None] & ((live & (t["lag"] > 192)) != (result > 0))
    rows = []
    for m, idx in frame.groupby("map").indices.items():
        u = idx[short[idx]]
        rows.append(
            dict(map=m, n=len(u), live=live[u].sum(), survive=(result[u] > 0).sum(), disagree=mismatch[u].sum())
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "weaveend.csv", index=False)
    np.savez(OUT / "weaveend-local.npz", hp=result, r=t["r"], tick=t["tick"])
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
