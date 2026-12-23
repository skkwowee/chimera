"""Align previous contact, +16 and +32 snapshots to the same post-freeze labels."""

import numpy as np
from crocoiteeuclasecordhorizon16 import (
    OUT,
    G,
    V,
    events,
    load,
    path,
    prior,
    resources,
    roles,
    rotate,
    spread,
    targets,
    zen,
)
from crocoiteeuclasecordhorizon16 import store as cord
from crocoiteeuclasezenithray16 import ray as physical


def store(name):
    return OUT / ("crocoiteeuclasedrift" + name + "-local.npz")


def snapshot(b, z, d, ray, t):
    s = b["s"]
    x = z["x"][s, np.where(z["off"] == t)[0].item()]
    before = z["x"][s, np.where(z["off"] == t - 16)[0].item()]
    k = str(t) + "_"
    held = z["view"][s, np.where(z["hs"] == t - 16)[0].item(), :, :][:, G, V]
    last = physical(before, before, before[:, :, 3:5])[:, G, V, 2]
    live = b["alive"]
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    rot = rotate(live)
    idx = np.arange(len(s))[:, None]
    ally = (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    dist = np.linalg.norm(x[:, None, :, :3] - x[:, :, None, :3], axis=3)
    proximity = np.exp(-dist / 700) * live[:, None, :]
    support = (proximity * ally).max(2)
    mask = d["mask"]
    _, total = resources(b, z, t)
    role, team = roles(b)

    def pool(q):
        a = q * mask
        t = a[:, G < 5]
        c = a[:, G >= 5]
        return np.c_[t.max(1) - c.max(1), t.sum(1) - c.sum(1)]

    clear = d[k + "range"][:, :, 2]
    smoke = d[k + "range"][:, :, 4]
    strength = ray[k + "now"][:, :, 0]
    w = d[k + "slots"][:, :, 24]
    projected = ray[k + "forward"][:, :, 0]

    gain = (strength - last).clip(0)
    move = d[k + "motion"]
    near = d[k + "range"][:, :, 0]
    aim = w * strength
    turn = move[:, :, 0]
    cross = d[k + "cover"]
    speed = ray[k + "speed"][:, :, 0]
    seen = aim * clear
    opened = clear * (1 - held)
    fields = [
        clear,
        smoke,
        aim,
        seen,
        aim * smoke,
        projected,
        turn,
        opened,
        gain * clear,
        seen * support[:, G],
        seen * speed,
        seen * cross[:, :, 1],
        seen * cross[:, :, 0],
        seen * (1 - x[:, V, 5] / 100),
        near * move[:, :, 2],
        strength * role[:, V, 0],
    ]
    out = dict(state=np.c_[b["state"], spread(), total, team], geometry=np.hstack([pool(q) for q in fields]))
    for name, start in (("early", t - 32), ("recent", t - 16), ("wrong", t - 32), ("swap", t - 16)):
        blocks = []
        for kind in ("step", "shot", "give", "take"):
            a = (count(kind, start, start + 16) > 0).astype(float)
            if name in ("wrong", "swap"):
                a = a[idx, rot]
            src = a[:, V]
            own = a[:, G]
            # Associate a source with each potential observer. These features do not imply audibility.
            blocks.extend(
                [
                    pool(src * near),
                    pool(src * near * turn),
                    pool(src * gain * w),
                    pool(src * projected),
                    pool(own * aim),
                    pool(own * seen * support[:, G]),
                ]
            )
        out[name] = np.hstack(blocks)

    return out


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        keep = f["32_valid"] & f["16_valid"]
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(zen("ray")) as f:
        ray = dict(f)
    r = z["r"][b["s"]]
    ticks = z["t"][b["s"]]
    rank = np.lexsort((b["killer"], ticks, r))
    u = rank[keep[rank]]
    q = u[np.unique(np.c_[r[u], ticks[u]], axis=0, return_index=True)[1]]
    keep = np.isin(np.arange(len(r)), q)
    prev = np.arange(len(r))
    same = r[q[1:]] == r[q[:-1]]
    prev[q[1:][same]] = q[:-1][same]
    gap = ticks - ticks[prev]
    assert (gap >= 0).all()
    for split in ("strict", "teams", "maps"):
        for role in ("_tr", "_te"):
            v = b[split + role]
            assert np.array_equal(v, v[:, prev])
    out = dict(keep=keep, prev=prev, gap=gap, net=targets(b, z, keep))
    for tick in (16, 32):
        for key, v in snapshot(b, z, d, ray, tick).items():
            out[str(tick) + "_" + key] = v
    with np.load(cord("horizon")) as ref:
        for key in ("state", "geometry", "early", "recent", "wrong"):
            np.testing.assert_allclose(out["32_" + key], ref[key], atol=1e-6)
        np.testing.assert_array_equal(out["net"], ref["net"])
    print(keep.sum(), (gap > 0).sum(), np.unique(r[keep]).size)
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
