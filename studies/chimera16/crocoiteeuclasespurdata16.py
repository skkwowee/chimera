"""Directed bomb routes, kit ownership and opening postplant exchange labels."""

import numpy as np
from crocoiteeuclaserelayweight16 import OUT, panel
from crocoiteeuclaserelayweight16 import store as relay
from gaprecovery16 import geometry


def store(k):
    return OUT / ("crocoiteeuclasespur" + k + "-local.npz")


def resources(d, n, live):
    r = n["r"]
    with np.load(OUT / "fusekit-local.npz") as f:
        ix = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][ix], r)
        np.testing.assert_array_equal(f["tick"][ix] + n["age"], n["tick"])
        kit = f["kit"][ix, -1].copy()
        gear = f["x"][ix, -1, :, 7] / 4500
    start = kit.copy()
    for (series, demo), rows in d.iloc[r].groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "rostergear_local" / f"{series}_{demo}.npz") as a:
            items = a["items"]
        for j, t, slot, *_rest in items[(items[:, 6] == 4) & (items[:, 2] >= 5)]:
            same = rows[r[rows] == j]
            elapsed = n["elapsed"][same]
            ok = (elapsed >= t) & (elapsed - n["age"][same] < t)
            kit[same[ok], int(slot)] = True
    print("updated", ((kit != start) & live).sum())
    return kit & live, gear * live


def labels(n, live):
    with np.load(OUT / "fusecover-events-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 5] == 1) & (e[:, 4] == 1) & (e[:, 2] >= 0) & (e[:, 3] >= 0) & (e[:, 2] // 5 != e[:, 3] // 5)]
    out = {k: np.full(len(live), -1, int) for k in ("g", "v", "reply", "kill", "trade")}
    state = np.zeros(len(live), int)
    for r in np.unique(n["r"]):
        rows = e[e[:, 0] == r]
        for i in np.where(n["r"] == r)[0]:
            dt = rows[:, 1] - n["age"][i]
            soon = (dt > 0) & (dt <= 128)
            if not soon.any():
                continue
            first = dt[soon].min()
            pairs = np.unique(rows[dt == first, 2:4], axis=0)
            if len(pairs) > 1:
                state[i] = 5
                continue
            g, v = pairs[0]
            assert live[i, g] and live[i, v]
            out["g"][i], out["v"][i], out["kill"][i] = g, v, first
            back = (dt > first) & (dt <= first + 128) & (rows[:, 3] == g) & (rows[:, 2] != v)
            if back.any():
                turn = dt[back].min()
                helper = rows[back & (dt == turn), 2][0]
                assert live[i, helper]
                out["reply"][i] = helper
                out["trade"][i] = turn
            state[i] = 1 + 2 * (g >= 5) + int(back.any())
    print("states", np.bincount(state), "later", (out["trade"] > 128).sum())
    return dict(**out, state=state)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(relay("grid")) as f, np.load(relay("roster")) as a:
        n = {k: f[k] for k in ("r", "tick", "age", "elapsed", "x", "bomb")}
        live = a["live"]
    line, route, _ = geometry(d, n["r"], n["x"][:, [0, -1], :, 2:5], n["bomb"])
    kit, gear = resources(d, n, live)
    with np.load(OUT / "fuseclock-local.npz") as f:
        ix = np.searchsorted(f["r"], n["r"])
        wait = f["wait"][ix]
        tap = np.where(wait < 0, 9999, wait - n["age"])
        assert (tap > 0).all()
    np.savez(store("data"), line=line, route=route, kit=kit, gear=gear, tap=tap, **labels(n, live))


if __name__ == "__main__":
    main()
