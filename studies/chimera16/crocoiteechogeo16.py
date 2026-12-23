"""Test whether cue directions add beyond heading toward impact,
other players and the opponent currently closest to the listener.
The spectator state retains geometry even when no cue was emitted.
"""

import time

import numpy as np
from crocoiteechonet16 import FILE as PRIOR
from crocoiteechonet16 import (
    development,
    features,
    fit,
    g,
    read,
    sample,
    sound,
    targets,
    tensor,
    torch,
)

FILE = PRIOR.with_name("crocoiteechogeo-scene-local.npz")


def scene(z):
    a, _, c = z["x"].transpose(1, 0, 2, 3)
    live = z["live"]
    yaw = np.deg2rad(c[:, :, 3])
    team = np.arange(10) // 5
    enemy = team[:, None] != team
    ally = ~enemy & ~np.eye(10, dtype=bool)
    impact = a[:, :, 5] > 0

    def context(pos, exists, kind):
        delta = pos[:, None, :, :3] - c[:, :, None, :3]
        dist = np.linalg.norm(delta, axis=3)
        angle = np.arctan2(delta[:, :, :, 1], delta[:, :, :, 0]) - yaw[:, :, None]
        who = np.arange(10)
        masks = [enemy & exists[:, None, :], ally & exists[:, None, :]]
        if kind == "contact":
            masks.extend([np.broadcast_to((who == z[key][:, None])[:, None], dist.shape) for key in ("i", "j")])
        else:
            masks.append(z["clear"][:, 2])
        out = []
        for mask in masks:
            weight = np.exp(-dist / 1200) * mask
            j = weight.argmax(2)
            valid = mask.any(2)
            selected = np.take_along_axis(angle, j[:, :, None], axis=2)[:, :, 0]
            out.extend(
                [
                    np.sin(selected) * valid,
                    np.cos(selected) * valid,
                    weight.max(2),
                    (np.sin(angle) * weight).sum(2) / 2,
                    (np.cos(angle) * weight).sum(2) / 2,
                ]
            )
        return np.stack(out, 2)

    return np.concatenate([context(a, impact, "contact"), context(c, live, "now")], 2) * live[:, :, None]


def design(d, z):
    base = features(d, z)("none").cpu().numpy()[:, :, :, :-14]
    geo = scene(z)
    f = read(z)

    def make(mode):
        v = sound(z, f, mode) * z["live"][:, :, None]
        if mode == "bare":
            v *= 0
        env = geo if mode != "bare" else geo * 0
        ext = np.concatenate([v, env], 2)
        return tensor(np.concatenate([base, np.repeat(ext[:, :, None], 2, 2)], 3).astype("f"))

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = design(d, z)
    y = tensor(targets(z, d).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("bare", "none", "full", "wrong", "older", "unsigned", "live", "current", "nostep", "noshot"):
            if split != "strict" and mode not in ("none", "full", "wrong", "older", "nostep", "noshot"):
                continue
            x = make(mode)
            save[split + "_" + mode] = np.mean([fit(x, y, tr, te, seed) for seed in (301, 302, 303)], 0)
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
