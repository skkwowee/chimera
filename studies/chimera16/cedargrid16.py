"""Who takes over on defense? Development spectator observations only.

Keep Oak's focus fixed. The reference defender is the living CT with
the shortest current raw route to that site, with ties broken by slot.
Their name here describes proximity, not a tactical assignment. At the
next regular pause, five seconds later, identify the nearest live CT
within 650 route units. If the round resolved or the bomb was planted
by then, use that outcome instead. The reference can retain coverage,
give way to another defender or leave the area vacant. For the last
two cases distinguish whether the reference died. Exclude four missing
continuing snapshots from spatial loss. No future position is an input.
"""

import numpy as np
from birchgrid16 import CACHE
from gapfresh16 import rotate
from history16 import OUT, development
from oaknet16 import read
from shoalgrid16 import REV

FILE = OUT / "cedargrid-local.npz"


def main():
    z = read()
    d = development()[0]
    r, live = z["r"], z["live"]
    u = np.arange(len(r))
    f = z["focus"]
    with np.load(OUT / "radargrid-local.npz") as h:
        route = h["dist"][r, :, :, :, 0][u, f]
    current = np.where(live, route[:, -1], 1e7)
    old = current[:, 5:].argmin(1) + 5
    assert live[u, old].all()
    anchor = np.arange(10) == old[:, None]
    near = current[u, old] <= 650
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    step = np.minimum(r + 1, len(d) - 1)
    active = z["site"] < 4
    ok = (group[r] == group[step]) & (sec[step] - sec[r] == 5)
    np.testing.assert_array_equal(z["known"], ok | ~active)
    k = np.flatnonzero(active & ok)
    nxt = np.searchsorted(r, step[k])
    np.testing.assert_array_equal(r[nxt], step[k])
    with np.load(OUT / "radargrid-local.npz") as h:
        future = h["dist"][step[k], :, -1, :, 0][np.arange(len(k)), f[k]]
    dist = np.where(live[nxt], future, 1e7)[:, 5:]
    chosen = dist.argmin(1)
    covered = dist.min(1) <= 650
    slot = np.full(len(r), 5)
    slot[k] = np.where(covered, chosen, 5)
    gone = ~live[nxt, old[k]]
    same = (slot[k] + 5) == old[k]
    assert not (gone & same).any()
    state = np.where(active, 0, z["site"] + 1)
    state[k] = np.where(same, 0, 2 * gone.astype(int) + 2 - covered.astype(int))
    changed = np.isin(state, [1, 3])
    assert ((slot[changed] + 5) != old[changed]).all()
    assert live[changed, slot[changed] + 5].all()
    np.testing.assert_array_equal((slot[k] < 5), np.isin(state[k], [0, 1, 3]))
    assert ((state >= 0) & (state < 8)).all()
    with np.load(CACHE) as h:
        np.testing.assert_array_equal(h["r"], r)
        grid = h["probe"]
        ready = h["ready"]

    def danger(key):
        x = grid[:, :, key]
        lane = x[:, :, :, 1] * (0.15 + 0.85 * x[:, :, :, 2].astype("f") / 255)
        aim = lane.reshape(len(r), 10, 5, 4) * ready[:, :, None, :]
        fire = aim.reshape(len(r), 50, 4)
        threat = fire[:, REV].reshape(len(r), 10, 5, 4)

        def peak(a):
            return (a * np.array([1, 0.9, 0.7, 0.45])).max((2, 3))

        return peak(aim), peak(threat)

    out, entry = danger(0)
    _, opposite = danger(3)
    with np.load(OUT / "wakeroute-local.npz") as h:
        np.testing.assert_array_equal(h["r"], r)
        smooth = h["dist"]
    peer = rotate(live)
    row = u[:, None]

    def pack(key):
        now = np.exp(-current / 850)
        home = np.exp(-smooth[u, f] / 850) * live[:, None]
        away = np.exp(-smooth[u, 1 - f] / 850) * live[:, None]
        raw = np.exp(-route / 850) * live[:, None]
        j = -3 if key == "prior" else -1
        progress = home[:, j] - home[:, j - 2]
        flow = away[:, j] - away[:, j - 2]
        recent = raw[:, j] - raw[:, j - 2]
        if key == "rotate":
            progress, flow, recent = [v[row, peer] for v in (progress, flow, recent)]
        if key == "fixed":
            progress, flow, recent = [np.zeros_like(v) for v in (progress, flow, recent)]
        danger = opposite if key == "reverse" else entry
        if key == "other":
            danger = danger[row, peer]

        def vs(v):
            return v - v[u, old, None]

        def best(v):
            a = v.reshape(len(r), 2, 5)
            s = np.partition(a, -2, axis=2)
            return np.where(a == s[:, :, -1:], s[:, :, -2:-1], s[:, :, -1:]).reshape(v.shape)

        spare = best(away[:, -1])
        second = best(now)
        signed = now - second
        closest = anchor.astype("f")
        features = [
            closest,
            near[:, None] + now * 0,
            second,
            signed,
            vs(now),
            vs(home[:, -1]),
            spare,
            now * spare,
            progress,
            flow,
            recent,
            vs(progress),
            vs(recent),
            progress * spare,
            flow * now,
            progress * closest,
            entry if key not in ("other", "reverse") else danger,
            out,
            best(danger),
            danger * closest,
            danger * now,
            danger * progress,
            best(danger) * progress,
            danger * vs(now),
        ]
        a = np.stack(features, 2).astype("f") * live[:, :, None]
        if key == "safe":
            a[:, :, 16:] = 0
        if key == "blank":
            a[:] = 0
        assert np.isfinite(a).all()
        return a

    blocks = {key: pack(key) for key in ("main", "rotate", "prior", "fixed", "reverse", "other", "safe", "blank")}
    print(
        "states",
        np.bincount(state[z["known"]]),
        "slots",
        np.bincount(slot),
        "initial",
        near.sum(),
        "ties",
        ((current[:, 5:] == current[u, old, None]).sum(1) > 1).sum(),
        ((dist == dist.min(1, keepdims=True)).sum(1)[covered] > 1).sum(),
        flush=True,
    )
    np.savez(FILE, r=r, live=live, old=old, anchor=anchor, near=near, state=state, slot=slot, dist=current, **blocks)


if __name__ == "__main__":
    main()
