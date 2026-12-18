"""Direction and timing of movement after nearby gunfire across all live opposing pairs."""

import numpy as np
from history16 import OUT
from holdlead16 import build as lead
from mutual16 import I, J, main
from social16 import peer_index


def build(h):
    valid, raw, names, mask = lead(h)
    base = raw[:, :, mask[names.index("forward")].astype(bool)]
    del raw
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0].mean((3, 4), dtype="f")
    base = np.dstack([base, grid, grid * (1 - grid)])
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    fire = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"]
    hits = np.load(OUT / "spraypast-local.npy")
    peer = peer_index(h[:, -1, :, 5] > 0)
    row = np.arange(len(h))[:, None]

    def directed(i, j):
        diff = h[:, -2, j, :3] - h[:, -2, i, :3]
        radius = np.linalg.norm(diff, axis=2)
        axis = diff[:, :, :2] / np.linalg.norm(diff[:, :, :2], axis=2, keepdims=True).clip(min=1)
        theta = np.rad2deg(np.arctan2(axis[:, :, 1], axis[:, :, 0]))

        def response(start, end):
            v = (fine[:, end, i, :2] - fine[:, end - 1, i, :2]) / 31.25
            u = (fine[:, start, i, :2] - fine[:, start - 1, i, :2]) / 31.25
            ok = fine[:, start - 1, i, 5] > 0

            def components(z):
                return (
                    (z * axis).sum(2),
                    abs(z[:, :, 0] * axis[:, :, 1] - z[:, :, 1] * axis[:, :, 0]),
                    np.linalg.norm(z, axis=2),
                )

            a, b, c = components(v)
            x, y, z = components(u)
            turn = (v * u).sum(2) / (c * z).clip(min=0.01)

            def err(t):
                return abs((fine[:, t, i, 3] - theta + 180) % 360 - 180)

            gain = (err(start) - err(end)) / 90
            return (
                np.dstack(
                    [a, b, c, a - x, b - y, c - z, turn, gain, (c < 0.16) & (z > 0.32), a < -0.3, a > 0.3, b > 0.5]
                ).clip(-1, 1)
                * ok[:, :, None]
            ).astype("f")

        now = response(12, 16)
        before = response(4, 8)
        near = radius < 1000
        active = fire[:, -2, j] & near
        fake = fire[row, -2, peer[:, j]] & near
        unseen = ~view[:, -2, i, j]
        post = fire[:, -1, i]
        age = hits[:, j, 0]
        known = (age > 32) & (age <= 64)
        personal = known & (hits[:, j, 1] == i)
        support = known & ~personal
        clock = np.dstack(
            [
                near,
                active,
                active * unseen,
                active * post,
                active * view[:, -1, i, j],
                personal,
                support,
                personal * post,
                support * post,
            ]
        )

        def gated(z, m):
            return z * m[:, :, None]

        return dict(
            clock=clock,
            allmove=now,
            response=gated(now, active),
            wrong=gated(now, fake),
            prior=gated(before, active),
            hidden=gated(now, active & unseen),
            help=gated(now, support),
        )

    left, right = directed(I, J), directed(J, I)
    fields = dict(base=base, **{k: np.dstack([left[k], right[k]]) for k in left})
    recipes = dict(uniform=[], clock=["clock"], movement=["clock", "allmove"])
    recipes.update({k: ["clock", "allmove", k] for k in ["response", "wrong", "prior", "hidden", "help"]})
    masks = np.stack(
        [
            np.concatenate([np.full(z.shape[2], k == "base" or k in keys) for k, z in fields.items()])
            for keys in recipes.values()
        ]
    )
    x = np.dstack(list(fields.values())).astype("f")
    assert np.isfinite(x).all()
    return valid, x, list(recipes), masks.astype("f")


if __name__ == "__main__":
    main(build, "dodgerace")
