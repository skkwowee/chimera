"""Carminite. Separate an ally's angle on the threat from a threat
aiming at another ally. Express both by a current smoke and flash
screen with angular decay. Controls rotate the opponent or remove
one direction, leaving second-opponent and personal features fixed.
"""

import time

import numpy as np
from carminitenet16 import ROOT, development, fit, g, prepare, rotate, tensor, torch, truth

FILE = ROOT / "carminitehelp-coupled-local.npz"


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
    wrong = companions(enemy)

    def make(name):
        track = wrong if name == "wrong" else real
        a = track.copy()
        if name in ("base", "cover"):
            a[:, :, [2, 3, 5]] = 0
        if name in ("base", "shared"):
            a[:, :, [0, 1, 4]] = 0
        b = rival
        return tensor(np.concatenate([x, a, b], 2).astype("f"))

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
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "cover", "shared", "full", "wrong"):
            x = make(name)
            p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + name] = p.astype("f2")
            print(split, name, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
