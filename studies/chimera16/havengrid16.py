"""Next damage, next kill and subsequent reply after an observed gun kill.

Match fordrole exactly. A directed event is one of 50 possible opposing
pairs. Keep all ten slots. The first unique opposing firearm kill at
ticks 1..63 or 64..192 defines the timing and direction. At the next
distinct kill tick through 192 classify continuation by that side,
a return kill on the new killer within 128 ticks, or another reversal.
Ties and no further opposing gun kill fall in the residual category.
The damage clock independently uses the first unique opposing firearm
hit. No post-cutoff features. All inputs are spectator estimates and
events do not establish what a player heard or saw. Development only.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from estuaryrole16 import core
from fordrole16 import features, read
from gapfresh16 import rotate
from grovespace16 import read as space
from history16 import OUT, development, load_forecasts
from volleyfirst16 import folds

SPLITS = ("strict", "maps", "teams", "extra")
I = np.repeat(np.arange(10), 5)
J = np.tile(np.arange(5), 10) + 5 * (I < 5)
FILE = OUT / "havengrid-local.npz"


def outcomes(d, t, z):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    n = len(key)
    delay = np.full((n, 3), 999, int)
    pos = np.full((n, 3), 50, int)
    past = np.zeros((n, 10, 10))
    reply = np.zeros(n, int)
    for q, (k, clock) in enumerate(zip(key, t["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, stamp, src, dst, gun, kind, amount = log[lo:hi].T
        lag = stamp - clock
        active = (src >= 0) & (dst >= 0) & (gun == 1) & (src // 5 != dst // 5)
        dmg = active & (kind == 0) & (amount > 0)
        recent = dmg & (lag > -32) & (lag <= 0)
        np.add.at(past[q], (src[recent], dst[recent]), amount[recent] / 100)
        future = (lag > 0) & (lag <= 192)
        kill = future & active & (kind == 1)
        for task in range(3):
            good = [kill, dmg & future, kill & (lag > delay[q, 0])][task]
            if not good.any():
                continue
            dt = lag[good].min()
            hit = good & (lag == dt)
            links = np.unique(src[hit] * 5 + dst[hit] % 5)
            if len(links) == 1:
                pos[q, task] = links[0]
                delay[q, task] = dt
        if pos[q, 2] < 50:
            a, b = pos[q, [0, 2]]
            if I[a] // 5 == I[b] // 5:
                reply[q] = 1
            elif I[a] == J[b] and delay[q, 2] - delay[q, 0] <= 128:
                reply[q] = 2
            else:
                reply[q] = 3
    np.testing.assert_array_equal(delay[:, 0], z["kill"])
    ok = pos[:, 0] < 50
    for k, idx in zip(["shooter", "victim"], [I, J], strict=True):
        np.testing.assert_array_equal(idx[pos[ok, 0]], z[k][ok])
    return delay, pos, reply, past


def attributes(t, g):
    x = t["x"][:, -1]
    live = x[:, :, 5] > 0
    with np.load(OUT / "havengun-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], t[k])
        timers = np.nan_to_num(f["x"])
        gun = f["items"]
        wait = f["wait"]
        loaded = f["loaded"]
    now = timers[:, -1]
    gunstate = np.stack(
        [
            loaded,
            wait / 64,
            loaded & (wait <= 1),
            loaded & (wait > 10),
            np.minimum(now[:, :, 1], 10) / 10,
            now[:, :, 2].clip(0, 1),
            now[:, :, 7].clip(0, 1),
            x[:, :, 8].clip(0, 30) / 30,
            (now[:, :, -1] != timers[:, 0, :, -1]),
            gun == "awp",
            np.isin(gun, ["ak-47", "m4a4", "m4a1-s"]),
            x[:, :, 18],
        ],
        axis=-1,
    )
    u = np.arange(len(x))
    k = g["focus"]
    d = t["dist"][u, 0, k]
    near = np.exp(-d / 700)
    other = np.exp(-t["dist"][u, 0, 1 - k] / 700)
    carried = x[:, :, 15] > 0
    holder = carried.argmax(1)
    on = g["held"][:, None]
    gap = np.linalg.norm(x[:, :, :3] - x[u, holder, None, :3], axis=-1)
    advance = g["momentum"][u, :, k] / 250
    site = np.stack(
        np.broadcast_arrays(
            near,
            other,
            d < 500,
            on,
            on * np.exp(-gap / 750),
            on * near[u, holder, None],
            carried,
            advance[:, 0],
            advance[:, 1],
            near * advance[:, 1],
        ),
        axis=-1,
    )
    return live, gunstate, site


def main():
    d = development()[0]
    t = core()
    z = read()
    g = space()
    r = t["r"]
    for src in [z, g]:
        np.testing.assert_array_equal(r, src["r"])
    delay, pos, reply, past = outcomes(d, t, z)
    live, weapon, site = attributes(t, g)
    valid = live[:, I] & live[:, J]
    u, i, j = z["u"], z["i"], z["j"]
    assert len(u) == valid.sum()
    feat = features(t, z)
    index = np.where(valid)
    np.testing.assert_array_equal(index[0], u)
    np.testing.assert_array_equal(index[1], i * 5 + j % 5)
    n = len(r)

    def dense(h):
        y = np.zeros((n, 50, h.shape[-1]), "f")
        y[valid] = h
        return y

    def pair(v):
        return np.concatenate([v[:, I], v[:, J]], axis=2).astype("f") * valid[:, :, None]

    peer = rotate(live)

    def swap(v):
        return pair(np.take_along_axis(v, peer[:, :, None], axis=1))

    # Form a directed response using the emitters, endpoints of recent
    # damage, and the current aim change of the potential listener.
    x = t["x"]
    now = np.exp(-degrees(x[:, -1]) / 18)
    old = np.exp(-degrees(x[:, 2]) / 18)
    recent = t["cues"][:, 1].clip(0, 3)
    older = t["cues"][:, 0].clip(0, 3)
    gap = np.linalg.norm(x[:, -1, I, :3] - x[:, -1, J, :3], axis=-1)

    def react(a, b, who):
        ix = np.arange(n)[:, None]
        s = who[:, I]
        v = who[:, J]
        facing = now[:, I, J]
        gain = facing - old[:, I, J]
        shot = a[ix, v, 0] * np.exp(-gap / 1200)
        step = a[ix, v, 1] * np.exp(-gap / 400)
        pressure = past[ix, v, s]
        return (
            np.stack(
                [
                    shot,
                    step,
                    pressure,
                    past[ix, s, v],
                    shot * gain,
                    step * gain,
                    pressure * gain,
                    shot * facing,
                    step * facing,
                    gain,
                    b[ix, v, 0],
                    b[ix, v, 1],
                    a[ix, s, 2],
                    a[ix, s, 3],
                ],
                axis=-1,
            ).astype("f")
            * valid[:, :, None]
        )

    static = feat["static"]
    size = static.shape[1]
    limit = feat["forward"].shape[1]
    dist = t["dist"][np.arange(n), 0, g["focus"]]
    near = g["held"] & ((dist * x[:, -1, :, 15]).sum(1) < 1200)
    token = np.broadcast_to(np.arange(10), live.shape)
    y = dict(
        r=r,
        tick=t["tick"],
        valid=valid,
        pos=pos,
        delay=delay,
        reply=reply,
        held=g["held"],
        near=near,
        carry=x[:, -1, :, 15] > 0,
        blind=z["blind"],
        base=dense(static[:, 1:]),
        front=dense(feat["forward"][:, size:]),
        back=dense(feat["reverse"][:, size:]),
        swing=dense(feat["swing"][:, limit:]),
        weapon=pair(weapon),
        peer=swap(weapon),
        site=pair(site),
        cue=react(recent, older, token),
        wrong=react(recent, older, peer),
    )
    for j in [0, 1, 2]:
        q = pos[:, j] < 50
        assert valid[q, pos[q, j]].all()
    for split in SPLITS:
        use, groups = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*[(a, b) for a, b in groups if b.any()], strict=True))
        assert not (train & test).any()
        np.testing.assert_array_equal(test.sum(0), use)
        y[split + "_train"] = train
        y[split + "_test"] = test
    np.savez(FILE, **y)
    rows = []
    for name, mask in dict(all=r >= 0, near=near, far=g["held"] & ~near, blind=z["blind"]).items():
        rows.append(
            dict(
                scope=name,
                n=mask.sum(),
                edges=valid[mask].sum(),
                early=(delay[mask, 0] < 64).sum(),
                late=((delay[mask, 0] >= 64) & (delay[mask, 0] <= 192)).sum(),
                hit=(pos[mask, 1] < 50).sum(),
                again=(reply[mask] == 1).sum(),
                traded=(reply[mask] == 2).sum(),
                reversed=(reply[mask] == 3).sum(),
                tied=z["tie"][mask].sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "havengrid.csv", index=False)


if __name__ == "__main__":
    main()
