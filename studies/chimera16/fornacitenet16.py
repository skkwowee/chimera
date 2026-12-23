"""Fornacite. Does the selected rival have another target in line?
Compare lateral overlap with a teammate and projected changes while
holding aim fixed. Extrapolation is geometric, without new ray casts.
Each added feature is zero if no matching live pair is available.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align
from adamitenet16 import k as scene
from carminitenet16 import ROOT, development, fit, g, prepare, rotate, tensor, torch, truth
from carminitescore16 import OLD, forecasts, risk

FILE = ROOT / "fornacitenet-spacing-local.npz"


def design(inputs, z):
    a = inputs["stride"].cpu().numpy().reshape(-1, 5, 5, 58)
    b = a.transpose(0, 2, 1, 3)
    other = np.concatenate(
        [
            b[:, :, :, 14:28],
            b[:, :, :, :14],
            b[:, :, :, 35:42],
            b[:, :, :, 28:35],
            b[:, :, :, 42:54],
            b[:, :, :, 56:58],
            b[:, :, :, 54:56],
        ],
        3,
    )
    v = np.concatenate([a, other], 1)
    threat = v[:, :, :, 41] * (1 - v[:, :, :, 19]) * (0.05 + v[:, :, :, 36] + v[:, :, :, 37]) + 0.1 * v[:, :, :, 38] * (
        v[:, :, :, 38] >= np.exp(-2)
    )
    peak = np.take_along_axis(v, threat.argmax(2)[:, :, None, None], 2)[:, :, 0] * (threat.max(2) > 0)[:, :, None]
    x = np.concatenate(
        [
            v.max(2)[:, :, :14],
            peak[:, :, 14:42],
            peak[:, :, 54:],
            v[:, :, :, 28:42].max(2),
            threat.sum(2, keepdims=True),
        ],
        2,
    )
    # The other four players on the same side share opponent order.
    slot = np.arange(10)
    row = np.arange(len(v))[:, None]
    j = threat.argmax(2)
    own = v.reshape(len(v), 2, 5, 5, 58)
    help_line = own[:, :, :, :, 34] * (1 - own[:, :, :, :, 5]) * (0.05 + own[:, :, :, :, 29] + own[:, :, :, :, 30])
    danger = threat.reshape(len(v), 2, 5, 5)
    best = threat.max(2)
    second = threat.copy()
    second[row, slot, j] = 0
    k = second.argmax(2)
    q = v[row, slot, k]
    rival = q[:, :, [14, 16, 19, 21, 22, 23, 27, 28, 34, 36, 37, 38, 41, 56, 57]] * (second.max(2) > 0)[:, :, None]

    def companions(choice):
        protect = help_line[row, slot // 5, :, choice].copy()
        exposed = danger[row, slot // 5, :, choice].copy()
        protect[row, slot, slot % 5] = 0
        exposed[row, slot, slot % 5] = 0
        return (
            np.stack(
                [
                    protect.max(2),
                    protect.sum(2),
                    exposed.max(2),
                    exposed.sum(2),
                    best * protect.max(2),
                    best * exposed.max(2),
                ],
                2,
            )
            * (best > 0)[:, :, None]
        )

    real = companions(j)
    peer = rotate(z["live"])
    enemy = peer[row, 5 * (1 - slot // 5) + j] % 5
    with np.load(RAYS) as data:
        ix = align(data, z)
        pose = data["pose"][ix]
        stride = data["stride"][ix]
    pos, look = scene.position(pose[:, None], 0)

    def shape(choice, step):
        target = 5 * (1 - slot // 5) + choice
        at = pos + step * stride
        offset = at - at[row, target]
        offset[:, :, 2] -= 16
        length = np.linalg.norm(offset, axis=2).clip(1)
        unit = offset / length[:, :, None]
        gaze = look[row, target]
        delta = np.linalg.norm(np.cross(gaze, offset), axis=2)
        ahead = (gaze * unit).sum(2) > 0
        own = np.stack([np.exp(-delta / 10), np.exp(-delta / 30)], 2) * ahead[:, :, None]
        pals = (slot[:, None] // 5) * 5 + np.arange(5)
        off = at[:, pals] - at[row, target][:, :, None]
        off[:, :, :, 2] -= 16
        lateral = np.linalg.norm(np.cross(unit[:, :, None], off), axis=3)
        depth = (off * unit[:, :, None]).sum(3)
        gap = length[:, :, None] - depth
        aimed = np.linalg.norm(np.cross(gaze[:, :, None], off), axis=3)
        opened = own_line[row, slot // 5, :, choice]
        valid = (pals != slot[:, None])[None] & (depth > 0) & (opened > 0)
        close = np.exp(-lateral / 20) * valid
        other = np.exp(-aimed / 16) * valid
        match = np.stack([close.max(2), (close * (gap > 0)).max(2), other.max(2), (close * other).max(2)], 2)
        return np.concatenate([own, match], 2) * (best > 0)[:, :, None]

    own_line = own[:, :, :, :, 41] * (1 - own[:, :, :, :, 19])
    now = shape(j, 0)
    ahead = shape(j, 8)
    past = shape(j, -8)
    wrong = shape(enemy, 0)

    def make(name):
        cur = (wrong if name == "wrong" else now).copy()
        if name == "base":
            cur *= 0
        if name == "self":
            cur[:, :, 2:] = 0
        if name == "mate":
            cur[:, :, :2] = 0
        nxt = {"move": ahead - now, "reverse": past - now}.get(name, now * 0)
        return tensor(np.concatenate([x, real, rival, cur, nxt], 2).astype("f"))

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = design(inputs, z)
    live = tensor(z["live"].astype("f"))
    y = tensor(truth(z))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(OLD) as f:
        for key in save:
            np.testing.assert_array_equal(f[key], z[key])
        death = {split: risk(f, split, z) for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"])}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "self", "mate", "full", "wrong", "move", "reverse"):
            if split != "strict" and name == "mate":
                continue
            x = make(name)
            p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + name] = forecasts(p, death[split])[:, :, 0].astype("f2")
            print(split, name, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
