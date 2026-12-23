"""Parse inventory at the exact gun landmark and previous tick. Development demos only."""

import numpy as np
import pandas as pd
from crocoiteeuclasejaderole16 import OUT, load
from crocoitefeedraw16 import ROOT, DemoParser, tasks
from inventory16 import ITEMS

FILE = OUT / "crocoiteeuclasegaleitems-local.npz"


def extract(path, a):
    starts = a["start"]
    ticks = a["t"][:, None] + np.array([-1, 0])
    roster = DemoParser(str(path)).parse_ticks(
        ["health", "team_num", "inventory"], ticks=np.unique(np.r_[starts, ticks.ravel()]).tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
    assert roster.index.is_unique
    lookup = {}
    for start in np.unique(starts):
        initial = roster.loc[start]
        order = [sorted(initial.index[(initial.team_num == side) & (initial.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        lookup[start] = order[0] + order[1]
    ids = np.array([lookup[t] for t in starts], np.uint64)
    ix = pd.MultiIndex.from_arrays([np.repeat(ticks.ravel(), 10), np.repeat(ids, 2, axis=0).ravel()])
    state = roster.reindex(ix)
    hp = state.health.fillna(0).to_numpy().reshape(-1, 2, 10)
    inv = np.array(
        [[items.count(k) for k in ITEMS] if isinstance(items, list) else [0] * len(ITEMS) for items in state.inventory],
        np.uint8,
    )
    return hp, inv.reshape(-1, 2, 10, len(ITEMS)) * (hp > 0)[..., None]


def main():
    root = ROOT.parent / "crocoiteeuclasegaleitems"
    root.mkdir(exist_ok=True)
    parts = []
    for i, (path, file, a) in enumerate(tasks()):
        cache = root / file.name
        if not cache.exists():
            hp, inv = extract(path, a)
            temp = cache.with_suffix(".tmp.npz")
            np.savez(temp, hp=hp, inv=inv, r=a["r"], t=a["t"], p=a["p"], w=a["w"])
            temp.replace(cache)
        with np.load(cache) as f:
            for field in ("r", "t", "p", "w"):
                np.testing.assert_array_equal(f[field], a[field])
            parts.append(dict(f))
        print(i, parts[-1]["inv"][:, 1, :, 0].sum(), flush=True)
    b, z, _, _ = load()
    all0 = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def key(x):
        return ((x["r"].astype(np.int64) * 10**7 + x["t"]) * 10 + x["p"]) * 10 + x["w"]

    order = np.argsort(key(all0))
    ix = order[np.searchsorted(key(all0)[order], key(z))]
    np.testing.assert_array_equal(key(all0)[ix], key(z))
    np.testing.assert_array_equal(all0["hp"][ix], z["x"][:, 3:5, :, 5])
    inv = all0["inv"][ix[b["s"]]]
    print(inv[:, 1].sum((0, 1)))
    assert not inv[:, :, 5:, 0].any() and inv[:, :, :, 0].sum(2).max() == 1
    np.savez(FILE, inv=inv)


if __name__ == "__main__":
    main()
