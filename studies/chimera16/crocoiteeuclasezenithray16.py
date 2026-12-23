"""Approximate crosshair misses in world units, including a short constant-motion projection."""

import numpy as np
from crocoiteeuclasexylemdata16 import G, V, rotate
from crocoiteeuclasezenithnet16 import load, prior, store


def ray(x, target, angles):
    pos = x[:, :, :3].copy()
    pos[:, :, 2] += 64 - 18 * x[:, :, 11]
    other = target[:, :, :3].copy()
    other[:, :, 2] += 64 - 18 * target[:, :, 11]
    az, el = np.deg2rad(angles).transpose(2, 0, 1)
    forward = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)], 2)[:, :, None]
    delta = other[:, None] - pos[:, :, None]
    front = (delta * forward).sum(3) > 0

    def miss(z):
        d = delta.copy()
        d[:, :, :, 2] -= z
        return np.linalg.norm(np.cross(d, forward), axis=3)

    head = miss(0)
    body = np.minimum(miss(17 - 4 * target[:, None, :, 11]), miss(31 - 8 * target[:, None, :, 11]))
    return (
        np.stack([np.exp(-head / 9), np.exp(-body / 14), np.exp(-np.minimum(head, body) / 35)], 3)
        * front[:, :, :, None]
    )


def main():
    b, z, _, _ = load()
    s = b["s"]
    row = np.arange(len(s))[:, None]
    rot = rotate(b["alive"])
    out = {}
    with np.load(prior("data")) as f:
        for t in (16, 32):
            k = str(t) + "_"
            prev, mid, x = [z["x"][s, np.searchsorted(z["off"], u)] for u in (t - 16, t - 8, t)]
            step = x[:, :, :3] - mid[:, :, :3]
            speed = (np.linalg.norm(step[:, :, :2], axis=2) / 32).clip(0, 1.5)
            earlier = (np.linalg.norm(mid[:, :, :2] - prev[:, :, :2], axis=2) / 32).clip(0, 1.5)
            stop = (earlier - speed).clip(0, 1)
            forward = x.copy()
            forward[:, :, :3] += step
            current = ray(x, x, x[:, :, 3:5])
            stale = ray(x, x, mid[:, :, 3:5])
            predicted = ray(x, forward, x[:, :, 3:5])
            fake = ray(x, x, x[row, rot, 3:5])
            for tag, v in dict(now=current, lag=stale, forward=predicted, wrong=fake).items():
                pieces = []
                for j, (g, i) in enumerate(((G, V), (V, G))):
                    valid = f[k + "range"][:, :, 2 + j] * f[k + "slots"][:, :, 24 - 13 * j]
                    aim = v[:, g, i]
                    clear = valid[:, :, None] * aim
                    pieces.extend([aim[:, :, 2], clear[:, :, 0], clear[:, :, 1], clear[:, :, 2]])
                out[k + tag] = np.stack(pieces, 2).astype("f")
            aim = out[k + "now"][:, :, [3, 7]]
            past = out[k + "lag"][:, :, [3, 7]]
            slots = np.stack([G, V], 1)
            out[k + "speed"] = np.concatenate([speed[:, slots], stop[:, slots], x[:, slots, 11]], 2).astype("f")
            out[k + "react"] = np.concatenate(
                [aim * stop[:, slots], aim * speed[:, slots], (aim - past).clip(0), np.minimum(aim, past)], 2
            ).astype("f")
            print(t, aim.max(), aim.mean())
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
