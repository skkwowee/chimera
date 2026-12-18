"""Separate emitter movement from step occurrence, radius and timing."""

import numpy as np
from competition16 import degrees
from history16 import OUT
from mutual16 import I, J, features, main


def build(h):
    valid, raw, names, mask = features(h)
    base = raw[:, :, mask[names.index("cover")].astype(bool)]
    del raw
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    s = h[:, -1]
    aim = np.exp(-degrees(s) / 15)
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1]
    d = s[:, J, :3] - s[:, I, :3]
    dist = np.linalg.norm(d, axis=2)
    near = np.exp(-dist / 800)
    axis = d[:, :, :2] / np.linalg.norm(d[:, :, :2], axis=2, keepdims=True).clip(min=1)
    v = np.diff(fine[:, -9:, :, :2], axis=1) / 31.25
    v *= (fine[:, -9:-1, :, 5] > 0)[..., None]
    v = v.clip(-1.5, 1.5)
    speed = np.linalg.norm(v, axis=3)

    def movement(i, sign):
        now = speed[:, -1, i]
        avg = speed[:, -4:, i].mean(1)
        peak = speed[:, -4:, i].max(1)
        prev = speed[:, :4, i].mean(1)
        radial = sign * (v[:, -1, i] * axis).sum(2)
        prior = sign * (v[:, -4:, i].mean(1) * axis).sum(2)
        return np.dstack(
            [
                now,
                peak,
                prev,
                avg,
                peak - now,
                avg > 0.55,
                radial,
                abs(radial),
                prior,
                near * radial,
                near * avg,
                near * peak,
            ]
        )

    row = np.arange(len(h))[:, None]

    def sound(i, j, k):
        e = step[:, k, j]
        delay = e[..., 1].astype(int) + 32 * (1 - k)
        t = 16 - delay // 8
        frac = (delay % 8)[..., None] / 8
        loc = fine[row, t, i, :3] * (1 - frac) + fine[row, t - 1, i, :3] * frac
        range_to = np.linalg.norm(loc - e[..., 3:], axis=2)
        present = (e[..., 0] > 0) & (fine[row, t - 1, i, 5] > 0)
        radius = e[..., 2]

        def fields(f):
            return np.dstack([f, f * aim[:, i, j], f * near, f * ~view[:, i, j]])

        return [fields(present), *(fields(present & (range_to <= radius * m)) for m in (0.65, 1, 1.5))]

    current = [np.dstack(pair) for pair in zip(sound(I, J, 1), sound(J, I, 1), strict=True)]
    older = np.dstack([sound(I, J, 0)[2], sound(J, I, 0)[2]])
    blocks = dict(
        base=base,
        motion=np.dstack([movement(I, 1), movement(J, -1)]),
        event=current[0],
        short=current[1],
        reach=current[2],
        long=current[3],
        prior=older,
    )
    recipes = dict(
        cover=[],
        step=["reach"],
        motion=["motion"],
        event=["motion", "event"],
        prior=["motion", "prior"],
        reach=["motion", "reach"],
        short=["motion", "short"],
        long=["motion", "long"],
        both=["motion", "event", "reach"],
    )
    active = np.stack(
        [
            np.concatenate([np.full(z.shape[-1], k == "base" or k in keys) for k, z in blocks.items()])
            for keys in recipes.values()
        ]
    )
    x = np.dstack(list(blocks.values())).astype("f")
    assert np.isfinite(x).all()
    return valid, x, list(recipes), active.astype("f")


if __name__ == "__main__":
    main(build, "mutualmotion")
