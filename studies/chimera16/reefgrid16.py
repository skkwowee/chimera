"""Anonymous slot continuity across earlier rounds of the same development demo.

Each freeze end orders players by side then platform ID exactly as in
fireclock. Store only the permutation into first-round slots. Check
every development pause against actual health in that order. No names or
IDs are written. No forecast consumes a future roster. Run --part 0
through --part 3 for disjoint shards, then --check to summarize.
"""

import argparse

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, development


def path(k):
    return OUT / f"reefgrid-{k}-local.npz"


def part(k):
    d, h = development()[:2]
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    wanted = set(sorted(groups)[k::4])
    order = np.full((len(d), 10), -1, dtype=np.int8)
    for name, key in sources():
        if key not in wanted:
            continue
        sel = groups[key]
        rows = d.iloc[sel]
        with np.load(OUT / "smokecenters_local" / (key.replace("/", "_") + ".npz")) as f:
            start = f["rounds"][:, 0]
        tick = start[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
        v = DemoParser(str(name)).parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[start, tick]).tolist())
        v = v[v.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        ids = None
        for rd, j in sorted(rows.groupby("round").indices.items()):
            x = v.loc[start[rd - 1]]
            slots = [i for team in [2, 3] for i in sorted(x.index[(x.health > 0) & (x.team_num == team)])]
            if ids is None:
                ids = pd.Index(slots)
            p = ids.get_indexer(slots)
            assert len(p) == 10 and (p >= 0).all() and ids.is_unique
            hp = v.health.reindex(pd.MultiIndex.from_product([tick[j], slots])).to_numpy().reshape(-1, 10)
            np.testing.assert_array_equal(hp, h[sel[j], -1, :, 5])
            order[sel[j]] = p
        wanted.remove(key)
        print(k, len(wanted), flush=True)
    assert not wanted
    np.savez(path(k), order=order)


def read():
    m = np.stack([np.load(path(k))["order"] for k in range(4)])
    assert ((m >= 0).sum(0) == 1).all()
    order = m.max(0)
    assert (np.sort(order, axis=1) == np.arange(10)).all()
    return order


def check():
    d = development()[0]
    p = read()
    assert ((p[:, :5] // 5) == p[:, :1] // 5).all()
    rows = []
    for name, j in dict(
        all=d.seconds >= 0, first=d["round"] <= 12, second=d["round"].between(13, 24), ot=d["round"] > 24
    ).items():
        x = d[j]
        rows.append(
            dict(
                scope=name,
                n=len(x),
                rounds=x.groupby(["series", "demo", "round"]).ngroups,
                demos=x.groupby(["series", "demo"]).ngroups,
                reversed=int((p[j, 0] >= 5).sum()),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "reefgrid.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--part", type=int, choices=range(4))
    a.add_argument("--check", action="store_true")
    opt = a.parse_args()
    if opt.check:
        check()
    elif opt.part is not None:
        part(opt.part)
    else:
        for i in range(4):
            part(i)
        check()
