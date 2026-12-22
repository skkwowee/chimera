"""Titanite. A named C4 recovery after a preplant gun death.

Sample only Zunyite loose reads 32 ticks after the kill. Use the
historical dropper position proxy, ray and route at kill time and
player motion through the read. A reported pickup in the next 320
ticks names one T even if that player dies. Survival is to the same
five-second endpoint or earlier round end. Eventual plant is a team
outcome. Time bins separate <1s, 1 to <2.5s, and 2.5 through 5s.
Future movement, damage, trade, plant, death, pickup and round win
are development labels only.
"""

import numpy as np
from gapfresh16 import rotate
from lazulitescore16 import OUT, setup
from titaniteroster16 import FILE as ROSTER

FILE = OUT / "titanitebank-labels-local.npz"
TASK = ("who", "late", "survive", "plant", "ahead", "win")


def build():
    z, b, u, fr, _ = setup()
    r = z["r"][u]
    t = z["tick"][u]
    keys = list(zip(r, t - 32, z["initiator"][u], z["fallen"][u], strict=True))

    def lookup(f, missing=False):
        index = {tuple(v): i for i, v in enumerate(f["kills"])}
        return np.array([index.get(a, -1) if missing else index[a] for a in keys])

    live = b["live"]
    with np.load(OUT / "dahliavalue-items-local.npz") as f:
        carrier = f["fields"][lookup(f), :, 0] & live
    with np.load(OUT / "gentianvalue-events-local.npz") as f:
        ids = lookup(f)
        rec = f["record"][ids]
        wait = f["wait"][ids].astype(int) - 32
    with np.load(OUT / "gentianvalue-grid-local.npz") as f:
        route = lookup(f, True)
        h = np.flatnonzero(~carrier.any(1) & (rec[:, 0] == 1) & (wait > 0) & (route >= 0))
        a = f["a"][route[h]]
        mirror = f["b"][route[h]]
        home = rec[h, 5:]
        np.testing.assert_allclose(home, f["home"][route[h]])
    assert len(h) == 2188
    assert (rec[h, 1] <= t[h] - 32).all()
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant = np.isin(r[h], f["r"])
        events = dict(zip(f["r"], f["tick"], strict=True))
        assert all(c < events.get(a, np.inf) for a, c in zip(r[h], t[h], strict=True))
    live = live[h]
    g = u[h]
    ix = np.arange(len(h))[:, None, None], np.arange(3)[None, :, None], z["order"][g, None, :]
    pose = z["pos"][g][ix]
    old = pose[:, 0]
    np.testing.assert_array_equal(live, pose[:, 2, :, 5] > 0)
    orig = old[:, :, 5] > 0
    centroid = (old[:, :, :3] * orig[:, :, None]).sum(1) / orig.sum(1, keepdims=True)
    back = 2 * centroid - home
    out = dict(
        u=g,
        h=h,
        r=r[h],
        t=t[h],
        age=rec[h, 2] + 0.5,
        died=rec[h, 3] > 0,
        left=(115 - z["time"][g]).clip(0),
        a=a,
        mirror=mirror,
        home=home,
        back=back,
        pose=pose,
        live=live,
        plant=plant,
        win=b["win_t"][h].astype(bool),
        wait=wait[h],
    )
    # Measure approach, survival and involvement in the first firefight for both teams.
    from anatasebank16 import load, tracks

    e, _ = load()
    index = {(a, c): i for i, (a, c) in enumerate(zip(e["r"], e["tick"], strict=True))}
    ids = [index[a, c - 32] for a, c in zip(r[h], t[h], strict=True)]
    x = tracks(e)[ids, 7:]
    np.testing.assert_array_equal(x[:, 0], pose[:, 2])
    d = b["d"][h]
    dist = np.linalg.norm(x[..., :3] - home[:, None, None], axis=-1)
    valid = (x[..., 5] > 0) & (d[:, None] > np.arange(13)[None, :, None] * 8)
    best = np.where(valid, dist, 1e6).min(1)
    close = dist[:, 0] - best >= 120
    slot = np.arange(10)
    out["aux"] = (
        np.stack(
            [
                close,
                best <= 200,
                d <= 320,
                b["a"][h, None] == slot,
                b["reply"][h, None] == slot,
                b["v"][h, None] == slot,
            ],
            -1,
        )
        & live[..., None]
    )
    print("clocks", len(h), len(np.unique(r[h])), out["aux"].sum((0, 1)), flush=True)
    for k in ("race", "mirror"):
        print(k, geom(out, k).shape, flush=True)
    with np.load(ROSTER) as f:
        np.testing.assert_array_equal(f["u"], u)
        np.testing.assert_array_equal(f["wait"], wait)
        picker = f["picker"][h]
    who = picker[:, None] == np.arange(5)
    np.testing.assert_array_equal(who.any(1), wait[h] <= 320)
    assert not (who & ~live[:, :5]).any()
    with np.load(OUT / "sinhalitebank-labels-local.npz") as f:
        np.testing.assert_array_equal(f["u"], u)
        common = f["opened"][h] & (f["pickup"][h] <= 320)
        print("inventory overlap", common.sum(), (f["picker"][h][common] == picker[common]).sum())
        np.testing.assert_array_equal(f["picker"][h][common], picker[common])
    out["y"] = np.stack(
        [
            who,
            who & (wait[h, None] >= 64),
            who & (d[:, :5] > 320),
            who & plant[:, None],
            who & (b["gap"][h, None] > 0),
            who & out["win"][:, None],
        ],
        -1,
    )
    print(TASK, out["y"].sum((0, 1)))
    return out


def geom(o, k):
    old, mid, x = np.moveaxis(o["pose"], 1, 0)
    live = o["live"]
    home, a = (o["back"], o["mirror"]) if k == "mirror" else (o["home"], o["a"])

    def delta(p):
        return home[:, None] - p[..., :3]

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    last = norm(delta(old))
    np.testing.assert_allclose(last[live], a[:, :10][live], atol=0.15)
    if k == "stale":
        x = mid = old
    rel = delta(x)
    dist = norm(rel)
    excess = (a[:, 10:20] - last).clip(0)
    route = dist + excess
    # Route and sight use only the player and the historical release.
    yaw = np.deg2rad(x[..., 3])
    face = (rel[..., 0] * np.cos(yaw) + rel[..., 1] * np.sin(yaw)) / norm(rel[..., :2]).clip(1)
    vel = x[..., :3] - mid[..., :3]
    if k == "reverse":
        vel = -vel
    pace = (norm(delta(mid)) - dist) / 62.5
    if k == "static":
        vel = vel * 0
    motion = [(last - dist) / 125, pace, norm(vel) / 62.5]
    for f in (1, 2, 4, 8):
        pred = norm(rel - f * vel)
        motion.extend([np.exp(-pred / 125), np.exp(-(pred + excess) / 400), (dist - pred) / (f * 62.5)])
    if k == "static":
        motion = [0 * v for v in motion]
    if k == "reverse":
        motion[:2] = [-v for v in motion[:2]]

    def nearest(v):
        m = np.where(live, v, 1e5).reshape(len(x), 2, 5)
        return np.repeat(m.min(2), 5, 1)

    delay = np.minimum(route / 225, 12)
    info = [np.exp(-dist / j) for j in (90, 250, 550, 1100)]
    info.extend([np.exp(-route / j) for j in (180, 450, 900)])
    info.extend(
        [
            delay,
            np.tanh((dist - nearest(dist)) / 300),
            np.tanh((route - nearest(route)) / 300),
            face,
            face * np.exp(-dist / 350),
            np.tanh(rel[..., 2] / 100),
            a[:, 20:30] * (k != "veil"),
            np.exp(-o["age"][:, None] / 3),
            o["died"][:, None],
            np.exp(-o["left"][:, None] / 16),
            np.tanh((o["left"][:, None] - delay - a[:, 32:34].min(1)[:, None] / 225 - 3.2) / 5),
        ]
    )
    g = np.stack(np.broadcast_arrays(*info, *motion), -1) * live[..., None]
    if k == "shuffle":
        g = g[np.arange(len(x))[:, None], rotate(live)] * live[..., None]
    if k == "blank":
        g *= 0
    assert np.isfinite(g).all()
    return g.astype("f").reshape(len(x), 2, 5, -1)


def read():
    with np.load(FILE) as f:
        return dict(f)


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
