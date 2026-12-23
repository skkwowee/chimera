"""Crosshair distance to estimated head and trunk in world units.
Project relative velocity for pose age plus eight ticks without wall
clipping. Freeze smoke and sight gates at pose time. Observer only.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align, k, rotate
from crocoiteorderfactor16 import (
    DUAL,
    ROOT,
    combine,
    development,
    enrich,
    fit,
    g,
    labels,
    mask,
    order,
    prepare,
    reports,
    tensor,
    torch,
    weights,
)
from scoroditevalue16 import eye

FILE = ROOT / "crocoitepathaim-geometry-local.npz"


def geometry(z, data):
    i = data["ix"]
    with np.load(RAYS) as f:
        j = align(f, z)[i]
        x = f["pose"][j]
        age = f["age"][j].astype(float)
        lines = f["rays"][j, :, :, 0]
        velocity = f["stride"][j]
    pos = eye(x)
    direction = k.position(x[:, None], 0)[1]
    live = z["live"][i]
    src = np.arange(10)
    opp = (src[:, None] // 5) != (src[None, :] // 5)
    legal = live[:, :, None] & live[:, None, :] & opp
    clear = lines[:, :, :, 1] & lines[:, :, :, 2] & legal & (x[:, :, 14, None] <= 0)
    peer = rotate(live)
    idx = np.arange(len(i))

    def alignment(t):
        q = pos + velocity * t[:, None, None]
        delta = q[:, None] - q[:, :, None]
        active = (delta * direction[:, :, None]).sum(3) > 0

        def error(drop):
            aim = delta.copy()
            aim[:, :, :, 2] -= drop
            dist = np.linalg.norm(np.cross(aim, direction[:, :, None]), axis=3)
            return dist.clip(0, 300)

        head = error(0)
        body = np.minimum(error(17 - 4 * x[:, None, :, 11]), error(31 - 8 * x[:, None, :, 11]))
        return (
            np.stack([np.exp(-head / 9), np.exp(-body / 14), np.exp(-np.minimum(body, head) / 35)], 3)
            * active[:, :, :, None]
            * legal[:, :, :, None]
        )

    cur = alignment(age * 0)
    later = alignment(age + 8)
    back = alignment(-age - 8)

    def design(name):
        def role(u, v):
            if name == "wrong":
                u = peer[idx, u]
            now = cur[idx, u, v].copy()
            vis = clear[idx, u, v, None]
            future = (back if name == "reverse" else later)[idx, u, v].copy()
            others = (clear[idx, u] * cur[idx, u, :, 2]).copy()
            others[idx, v] = 0
            incoming = (clear[idx, :, u] * cur[idx, :, u, 2]).copy()
            incoming[idx, v] = 0
            comp = np.c_[others.max(1), others.sum(1), incoming.max(1), incoming.sum(1)]
            if name in ("still", "base"):
                future *= 0
            if name in ("pair", "base"):
                comp *= 0
            if name == "base":
                now *= 0
            return np.c_[now, now * vis, future * vis, comp]

        a, h, o = [data[key] for key in ("player", "helper", "rival")]
        q = np.c_[role(o, a), role(h, o)]
        if name == "rival":
            q[:, 13:] = 0
        if name == "helper":
            q[:, :13] = 0
        return tensor(q.astype("f"))

    return design


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = enrich(inputs, z)
    bins, state, a, h = labels(z, data)
    y = order(a, h)
    shot = reports(z, data, "full")[0]
    target = np.zeros((len(y), 6, 9), "f")
    target[:, 0] = np.eye(9)[bins]
    target[:, 1] = np.eye(9)[shot]
    for j, v in enumerate(DUAL):
        i = bins == v
        assert mask()[j, y[i] - 5].all()
        target[i, j + 2, y[i] - 4] = 1
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    ix = data["ix"]
    w = weights(z, data)
    x = make("weapons")
    geo = geometry(z, data)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "full", "wrong", "reverse", "still", "pair", "rival", "helper"):
            if split != "strict" and name in ("rival", "helper", "reverse"):
                continue
            xx = torch.cat([x, geo(name)], 1)
            seeds = (321, 322, 323)
            t = tensor(target)
            p = np.mean([fit(xx, t, np.sqrt(w), tr[:, ix], te[:, ix], seed) for seed in seeds], 0)
            c = p[:, 2:, 1:6]
            q = combine(p[:, 0], c)
            save[split + "_" + name] = q
            save[split + "_" + name + "inner"] = c
            save[split + "_" + name + "bins"] = p[:, 0]
            print(split, name, round(time.monotonic() - start, 2), ((q - np.eye(10)[y]) ** 2).sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
