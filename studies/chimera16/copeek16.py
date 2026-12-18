"""Exposure to another attacker on a shared victim path after nearby fire."""

import numpy as np
from competition16 import degrees
from history16 import OUT
from holdlead16 import build as lead
from mutual16 import I, J, main
from social16 import peer_index


def build(h):
    valid, raw, names, mask = lead(h)
    base = raw[:, :, mask[names.index("forward")].astype(bool)]
    del raw
    paths = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0].mean(3, dtype="f")
    grid = paths.mean(3)
    base = np.dstack([base, grid, grid * (1 - grid)])
    x = h[:, -1]
    live = x[:, :, 5] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    shot = fire[:, -2] > 0
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2, :, 1]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    aim = np.exp(-degrees(x)[:, I, J] / 20)
    item, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    quality = (0.2 + 0.8 * aim) * (0.25 + 0.75 * ready[:, I])
    row = np.arange(len(h))[:, None]
    peer = peer_index(live)
    old = h[:, -2]
    diff = old[:, I, :3] - old[:, J, :3]
    radius = np.linalg.norm(diff, axis=2)
    near = radius <= 1000
    e = step[:, I]
    lag = e[:, :, 1:2] / 32
    loc = old[:, J, :3] * (1 - lag) + h[:, -3, J, :3] * lag
    sound = (e[:, :, 0] > 0) & (np.linalg.norm(loc - e[:, :, 3:], axis=2) <= e[:, :, 2])

    def others(z):
        a = z.reshape(len(x), 2, 5, 5, -1)
        return (a.sum(2, keepdims=True) - a).reshape(z.shape)

    weight = quality * valid
    secondary = paths * weight[:, :, None, None]
    armed = shot[:, I] & near
    pressure = others(secondary)
    fired = others(secondary * armed[:, :, None, None])
    count = others((armed & valid).astype("f"))
    previous = others((valid & view[:, -2, I, J]).astype("f"))
    stepcount = others((valid & sound).astype("f"))
    common = np.dstack(
        [
            count,
            count * aim,
            previous,
            stepcount,
            stepcount * aim,
            pressure.mean(3),
            fired.mean(3),
            others(weight * view[:, -1, I, J]),
        ]
    )

    def overlap(a, b):
        return np.dstack([(paths * a).mean(3), (paths * b).mean(3)])

    def moved(z):
        return z[row, I * 5 + peer[:, J] % 5]

    joint = overlap(pressure, fired)
    independent = np.dstack([grid * pressure.mean(3), grid * fired.mean(3)])
    earlier = np.dstack([(paths[:, :, 1:] * pressure[:, :, :-1]).mean(3), (paths[:, :, 1:] * fired[:, :, :-1]).mean(3)])
    later = np.dstack([(paths[:, :, :-1] * pressure[:, :, 1:]).mean(3), (paths[:, :, :-1] * fired[:, :, 1:]).mean(3)])
    fake = others(secondary * (shot[row, peer[:, I]] & near)[:, :, None, None])
    oldfire = others(secondary * ((fire[:, -4, I] > 0) & near)[:, :, None, None])
    fields = dict(
        base=base,
        common=common,
        independent=independent,
        joint=joint,
        wrong=overlap(moved(pressure), moved(fired)),
        shift=overlap(np.roll(pressure, 1, 2), np.roll(fired, 1, 2)),
        order=np.dstack([earlier, later]),
        fake=overlap(pressure, fake),
        old=overlap(pressure, oldfire),
    )
    models = dict(uniform=[], common=["common"], independent=["common", "independent"])
    models.update({k: ["common", "independent", k] for k in ["joint", "wrong", "shift", "order", "fake", "old"]})
    masks = np.stack(
        [
            np.concatenate([np.full(z.shape[2], k == "base" or k in keys) for k, z in fields.items()])
            for keys in models.values()
        ]
    )
    z = np.dstack(list(fields.values())).astype("f")
    assert np.isfinite(z).all()
    return valid, z, list(models), masks.astype("f")


if __name__ == "__main__":
    main(build, "copeek")
