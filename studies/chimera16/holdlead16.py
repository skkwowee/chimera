"""Compare frozen aim to current and extrapolated opponent positions."""

import numpy as np
from history16 import OUT
from mutual16 import I, J, main
from mutualmotion16 import build as motion
from social16 import peer_index


def build(h):
    valid, raw, names, mask = motion(h)
    base = raw[:, :, mask[names.index("reach")].astype(bool)]
    del raw
    x = h[:, -1]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    peer = peer_index(x[:, :, 5] > 0)
    row = np.arange(len(x))[:, None]
    ray = np.load(OUT / "fineray-local.npy", mmap_mode="r")
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(3)
    hist = np.load(OUT / "pastview-local.npz")
    blind = hist["flash"][:, -1] > 0
    smoke = hist["smoke"][:, -1]
    event = np.load(OUT / "demosound-local.npz")["events"][:, -2, :, 1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2] > 0
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)

    def velocity(t):
        v = (fine[:, t, :, :2] - fine[:, t - 1, :, :2]) * 8
        return (
            v
            * np.minimum(1, 250 / np.linalg.norm(v, axis=2).clip(min=1))[:, :, None]
            * (fine[:, t - 1, :, 5] > 0)[:, :, None]
        )

    v = velocity(-1)
    old = velocity(-9)

    def directed(i, j):
        rel = x[:, j, :3] - x[:, i, :3]
        rel[:, :, 2] += 18 * x[:, i, 11] - 18 * x[:, j, 11]
        forward = facing[:, i]

        def align(shift):
            d = rel.copy()
            d[:, :, :2] += shift
            dot = (d * forward).sum(2) / np.linalg.norm(d, axis=2).clip(min=1)
            return np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 4)

        current = align(0)
        opening = blocked[:, i, j]
        rays = ray[:, i, j, 0]
        clear = ~(blind[:, i] | smoke[:, i, j])
        control = np.dstack(
            [current, current**2, opening, current * opening, rays[:, :, 1], rays[:, :, 1] * current, clear * current]
        )

        def forecast(w):
            z = []
            for t, k in [(0.125, 0), (0.25, 0), (0.5, 1)]:
                a = align(t * (w - v[:, i]))
                line = rays[:, :, k]
                z.extend([a, a * line, a * opening * line * clear])
            return np.dstack(z)

        e = event[:, j]
        lag = e[:, :, 1:2] / 32
        listener = h[:, -2, i, :3] * (1 - lag) + h[:, -3, i, :3] * lag
        step = (e[:, :, 0] > 0) & (np.linalg.norm(listener - e[:, :, 3:], axis=2) <= e[:, :, 2])

        def hold(t):
            turn = abs((fine[:, t, i, 3] - fine[:, t - 4, i, 3] + 180) % 360 - 180)
            steady = np.exp(-turn / 5) * (fine[:, t - 4, i, 5] > 0)
            z = steady * align(0.25 * (v[:, j] - v[:, i]))
            return np.dstack([steady, z, z * opening, z * opening * rays[:, :, 0], z * step, z * fire[:, j]])

        return dict(
            control=control,
            forward=forecast(v[:, j]),
            reverse=forecast(-v[:, j]),
            older=forecast(old[:, j]),
            peer=forecast(v[row, peer[:, j]]),
            hold=hold(-1),
            prior=hold(-5),
        )

    left, right = directed(I, J), directed(J, I)
    blocks = dict(base=base, **{k: np.dstack([left[k], right[k]]) for k in left})
    recipes = dict(
        motion=[],
        control=["control"],
        forward=["control", "forward"],
        reverse=["control", "reverse"],
        older=["control", "older"],
        peer=["control", "peer"],
        hold=["control", "forward", "hold"],
        prior=["control", "forward", "prior"],
    )
    active = np.stack(
        [
            np.concatenate([np.full(v.shape[2], k == "base" or k in keys) for k, v in blocks.items()])
            for keys in recipes.values()
        ]
    )
    result = np.dstack(list(blocks.values())).astype("f")
    assert np.isfinite(result).all()
    return valid, result, list(recipes), active.astype("f")


if __name__ == "__main__":
    main(build, "holdlead")
