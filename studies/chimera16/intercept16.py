"""Closest approach of enemy head and chest to the replay aim ray."""

import numpy as np
from history16 import OUT
from holdlead16 import build as lead
from mutual16 import I, J, main


def build(h):
    valid, raw, names, mask = lead(h)
    base = raw[:, :, mask[names.index("forward")].astype(bool)]
    del raw
    x = h[:, -1]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    f = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    ray = np.load(OUT / "fineray-local.npy", mmap_mode="r")
    hist = np.load(OUT / "pastview-local.npz")
    view = hist["possible"][:, -1]
    clear = ~hist["smoke"][:, -1] & (hist["flash"][:, -1, :, None] <= 0)

    def velocity(t):
        v = (fine[:, t, :, :3] - fine[:, t - 1, :, :3]) * 8
        v[:, :, 2] = 0
        return (
            v
            * np.minimum(1, 250 / np.linalg.norm(v, axis=2).clip(min=1))[:, :, None]
            * (fine[:, t - 1, :, 5] > 0)[:, :, None]
        )

    v = velocity(-1)
    old = velocity(-9)

    def directed(i, j):
        axis = f[:, i]
        pos = x[:, j, :3] - x[:, i, :3]
        pos[:, :, 2] += 18 * (x[:, i, 11] - x[:, j, 11])

        def perp(z):
            return z - axis * (z * axis).sum(2, keepdims=True)

        def crossing(w):
            dv = perp(w)
            cols = []
            for height, width in [(0, 10), (19, 18)]:
                d = pos.copy()
                d[:, :, 2] -= height * (1 - 0.25 * x[:, j, 11])
                offset = perp(d)
                t = (-(dv * offset).sum(2) / (dv * dv).sum(2).clip(min=1)).clip(0, 0.5)
                miss = np.linalg.norm(offset + t[:, :, None] * dv, axis=2)
                active = ((d + w * t[:, :, None]) * axis).sum(2) > 0
                close = active * np.exp(-miss / width)
                line = np.where(
                    t < 0.125,
                    view[:, i, j],
                    np.where(t < 0.375, ray[:, i, j, 0, 0], ray[:, i, j, 0, 1]) & clear[:, i, j],
                )
                cols.extend([close, close * line, close * line * t * 2, close * (t > 0) * (t < 0.5)])
            return np.dstack(cols)

        relative = v[:, j] - v[:, i]
        return dict(
            static=crossing(np.zeros_like(relative)),
            both=crossing(relative),
            mirror=crossing(-relative),
            selfonly=crossing(-v[:, i]),
            target=crossing(v[:, j]),
            prior=crossing(old[:, j] - old[:, i]),
        )

    left, right = directed(I, J), directed(J, I)
    fields = dict(base=base, **{k: np.dstack([left[k], right[k]]) for k in left})
    recipes = dict(forward=[], static=["static"], **{k: ["static", k] for k in left if k != "static"})
    active = np.stack(
        [
            np.concatenate([np.full(v.shape[2], k == "base" or k in keys) for k, v in fields.items()])
            for keys in recipes.values()
        ]
    )
    z = np.dstack(list(fields.values())).astype("f")
    assert np.isfinite(z).all()
    return valid, z, list(recipes), active.astype("f")


if __name__ == "__main__":
    main(build, "intercept")
