"""All ten positions around a fresh preplant firearm injury in development.

Require at least one second since freeze, an unambiguous shooter and
no positive opposing firearm injury to that victim in the preceding
64 ticks. Repeated episodes are allowed. Retain deaths and short
rounds. Absolute demo ticks. Zero every pose beyond the round.
Local caches only. Use --part 0/1 for optional parallel extraction.
"""

import sys

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import DEST, OUT, development

OFF = np.array([-64, -32, -16, -8, -1, 0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256, 320])


def read():
    with np.load(OUT / "refugegrid-local.npz") as f:
        return dict(f)


def extract(path, key, frame, hit):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    plant = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
    rows = []
    for rnd, sub in frame.groupby("round"):
        r = sub.index.min()
        a, b = bounds[rnd - 1]
        p = a + plant[rnd - 1] if np.isfinite(plant[rnd - 1]) else np.inf
        h = hit[hit[:, 0] == r]
        for _row, t, i, j, _, _, val in h:
            if t < a + 64 or t >= p or t > b:
                continue
            same = h[h[:, 3] == j, 1]
            if (same == t).sum() > 1 or ((same < t) & (same >= t - 64)).any():
                continue
            rows.append((r, t, i, j, val, a, b - t, p))
    r, t, i, j, dmg, s, remaining, p = np.array(rows).T
    r, t, i, j, dmg, s, remaining = [v.astype(int) for v in [r, t, i, j, dmg, s, remaining]]
    ticks = t[:, None] + OFF
    demo = DemoParser(str(path))
    roster = demo.parse_ticks(
        ["team_num", *FIELDS], ticks=np.unique(np.r_[bounds[:, 0], ticks[remaining[:, None] >= OFF]]).tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert roster.index.is_unique
    lookup = {}
    for tick in np.unique(s):
        at = roster.loc[tick]
        order = [sorted(at.index[(at.team_num == side) & (at.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        lookup[tick] = order[0] + order[1]
    ids = np.asarray([lookup[tick] for tick in s], np.uint64)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(ticks.ravel(), 10), np.broadcast_to(ids[:, None], (*ticks.shape, 10)).ravel()]
    )
    x = roster.reindex(index)[FIELDS].fillna(0).to_numpy("f").reshape(len(r), len(OFF), 10, -1)
    x[remaining[:, None] < OFF] = 0
    return dict(r=r, tick=t, i=i, j=j, dmg=dmg, start=s, remaining=remaining, plant=p, x=x)


def main():
    d = development()[0]
    folder = OUT / "refugegrid_local"
    folder.mkdir(exist_ok=True)
    names = d.series.astype(str) + "/" + d.demo
    parts = d.groupby(names).indices
    lookup = {name: p for p, name in sources() if name in parts}
    assert len(parts) == len(lookup) == 83
    events = np.load(OUT / "popfire-local.npz")["events"]
    r, t, i, j, gun, kind, amount = events.T
    hit = events[(kind == 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (amount > 0)]
    part = int(sys.argv[2]) if len(sys.argv) > 1 and sys.argv[1] == "--part" else None
    cache = []
    for k, (name, ix) in enumerate(parts.items()):
        if part is not None and k % 2 != part:
            continue
        key = name.replace("/", "_")
        f = folder / (key + ".npz")
        if not f.exists():
            z = extract(lookup[name], key, d.iloc[ix], hit)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, **z)
            tmp.replace(f)
            print(k, key, len(z["r"]), flush=True)
        if part is None:
            with np.load(f) as tab:
                cache.append(dict(tab))
    if part is not None:
        return
    v = {k: np.concatenate([z[k] for z in cache]) for k in cache[0]}
    z = np.lexsort((v["j"], v["tick"], v["r"]))
    v = {k: p[z] for k, p in v.items()}
    v["off"] = OFF
    temp = OUT / "refugegrid.tmp.npz"
    np.savez(temp, **v)
    temp.replace(OUT / "refugegrid-local.npz")
    rows = []
    for j, dt in enumerate(OFF):
        u = np.arange(len(v["r"]))
        alive = v["x"][u, j, v["j"], 5] > 0
        shooter = v["x"][u, j, v["i"], 5] > 0
        rows.append(
            dict(
                offset=dt,
                n=len(u),
                victim=alive.sum(),
                shooter=shooter.sum(),
                both=(alive & shooter).sum(),
                ended=(v["remaining"] < dt).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "refugegrid.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
