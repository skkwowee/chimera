"""Model approximate crosshair error in the target plane around the
first available shot. Freeze aim and extrapolate both positions. No
collision simulation, recoil correction or future trajectory input.
Compare to stationary, earlier, reversed and wrong-clock controls.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align, k, rotate
from adamitenow16 import current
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
from crocoitepathaim16 import geometry
from scoroditevalue16 import eye

FILE = ROOT / "crocoitepathready-clock-local.npz"


def plane(z, data):
    i = data["ix"]
    with np.load(RAYS) as f:
        j = align(f, z)[i]
        x = f["pose"][j]
        age = f["age"][j].astype(float)
        velocity = f["stride"][j]
    pos = eye(x)
    direction = k.position(x[:, None], 0)[1]
    wait = current(z)[2][i]
    peer = rotate(z["live"][i])
    idx = np.arange(len(i))

    def design(name):
        def role(u, v):
            j = peer[idx, u] if name == "wrong" else u
            t = age + wait[idx, j].clip(0, 16)
            if name == "now":
                t = age
            if name == "eight":
                t = age + 8
            if name == "static":
                t = age * 0
            if name == "reverse":
                t = -t
            ray = direction[idx, u]
            yaw = np.deg2rad(x[idx, u, 3])
            right = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 1)
            up = np.cross(ray, right)
            delta = pos[idx, v] - pos[idx, u]
            dv = velocity[idx, v] - velocity[idx, u]

            def fields(t):
                d = delta + dv * t[:, None]
                depth = (d * ray).sum(1)
                lateral = np.abs((d * right).sum(1))
                vertical = (d * up).sum(1)
                height = 38 - 10 * x[idx, v, 11]
                gap = np.maximum.reduce([vertical, -height * up[:, 2] - vertical, np.zeros_like(vertical)])
                err = np.hypot(lateral, gap)
                head = np.hypot(lateral, vertical)
                width = 10 + np.maximum(depth, 0) * 0.004
                return (
                    np.c_[
                        np.exp(-lateral / 12),
                        np.exp(-np.abs(vertical) / 12),
                        np.exp(-gap / 16),
                        np.exp(-err / width),
                        np.exp(-head / 6),
                        np.exp(-err / 7),
                        (vertical > 0) * np.exp(-err / 16),
                        (vertical < 0) * np.exp(-err / 16),
                    ]
                    * (depth > 0)[:, None]
                )

            a = fields(t)
            if name == "base":
                a *= 0
            if name == "horizontal":
                a[:, 1:] = 0
            return a

        a, h, o = [data[key] for key in ("player", "helper", "rival")]
        return tensor(np.c_[role(o, a), role(h, o)].astype("f"))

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
    x = torch.cat([x, geometry(z, data)("full")], 1)
    geo = plane(z, data)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "ready", "wrong", "reverse", "now", "eight", "static", "horizontal"):
            if split != "strict" and name in ("eight", "horizontal", "reverse"):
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
