"""Live kit holders, stale grenades and conditional labels on development reads."""

import numpy as np
from crocoiteeuclasenorthnav16 import OUT, load
from crocoiteeuclasenorthnav16 import store as north


def store(k):
    return OUT / ("crocoiteeuclaseorbit" + k + "-local.npz")


def gear(d, n):
    r = n["r"]
    age = n["t"] - n["start"]
    assert age.min() >= 128
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 1]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    kit = freeze[:, 5:, 5] > 0
    gren = freeze[:, :, 7:12].copy()
    groups = d.groupby(["series", "demo", "round"]).indices
    tick = d.seconds.to_numpy() * 64
    meta = d.iloc[r].reset_index(drop=True)
    for (series, demo), idx in meta.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "rostergear_local" / f"{series}_{demo}.npz") as a:
            items = a["items"]
        events = items[(items[:, 6] == 4) & (items[:, 1] > 128) & (items[:, 2] >= 5)]
        for rnd, rows in meta.iloc[idx].groupby("round").indices.items():
            ids = groups[series, demo, rnd]
            i = idx[rows]
            assert (r[i] == ids.min()).all()
            for event in events[events[:, 0] == ids.min()]:
                kit[i[age[i] >= event[1]], int(event[2]) - 5] = True
            for j in i:
                past = ids[tick[ids] <= age[j]]
                if len(past):
                    gren[j] = inv[past[tick[past].argmax()], -1, :, 1:6]
    live = n["live"]
    added = kit & live[:, 5:] & (freeze[:, 5:, 5] == 0)
    print("pickup updates", added.sum(), "kit reads", (kit & live[:, 5:]).any(1).sum())
    return kit & live[:, 5:], gren * live[:, :, None]


def main():
    b, _, d, _ = load()
    with np.load(north("nav")) as a:
        n = dict(a)
    kit, gren = gear(d, n)
    a = n["plant"] <= 768
    out = dict(kit=kit, gren=gren)
    with np.load(OUT / "fuseclock-local.npz") as f:
        j = np.searchsorted(f["r"], n["r"][a])
        np.testing.assert_array_equal(f["r"][j], n["r"][a])
        np.testing.assert_array_equal(f["tick"][j], n["t"][a] + n["plant"][a])
        for key, v in dict(touch=f["wait"][j] >= 0, defuse=f["completed"][j] > 0, blast=f["end"][j] == 2624).items():
            out[key] = np.zeros(len(a), bool)
            out[key][a] = v
            print(key, v.sum())
    assert (out["touch"] >= out["defuse"]).all()
    np.testing.assert_array_equal(out["defuse"][a], b["win"][n["q"][a]] == 0)
    np.savez(store("gear"), **out)


if __name__ == "__main__":
    main()
