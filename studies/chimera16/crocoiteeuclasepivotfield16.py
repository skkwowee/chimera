"""Paired site approaches, overlapping cover, as-of action and orientation."""

import numpy as np
from crocoiteeuclasemeritquiet16 import lumen, raw, rotate
from crocoiteeuclaseorbitgear16 import store as orbit
from crocoiteeuclasepivotevent16 import OUT, north, store

T = np.repeat(np.arange(5), 5)
C = 5 + np.tile(np.arange(5), 5)


def actions(n):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, h, gun, kind, dmg = f["events"].T
    valid = (kind == 2) & (gun == 1) & (g >= 0) & (g < 10)
    keys = np.sort((100 * r[valid].astype(np.int64) + g[valid]) * 10**7 + t[valid])
    tick = (100 * n["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + n["t"][:, None]
    act = n["act"].copy()
    for lag, col in ((16, 1), (0, 5)):
        count = np.searchsorted(keys, tick - lag, "right") - np.searchsorted(keys, tick - lag - 16, "right")
        act[:, :, col] = n["live"] * (count / 3).clip(0, 1)
    return act


def features(n, g, s, old):
    live = n["live"]
    row = np.arange(len(live))[:, None]
    alt = rotate(live)

    def rep(x):
        return np.repeat(x[:, None], 2, axis=1)

    def both(v):
        return rep(np.concatenate([v[:, T], v[:, C]], 2))

    def stack(*x):
        return np.stack(x, -1)

    def geometry(s):
        dv = s["xyz"][:, C] - s["xyz"][:, T]
        dist = np.linalg.norm(dv, axis=2).clip(1)

        def view(i, j, sign):
            focus = np.exp(-5 * np.arccos(((s["axis"][:, i] * dv).sum(2) * sign / dist).clip(-1, 1)))
            ray = s["view"][:, i, j]
            clear = 1 - (s["remain"][:, i] / 2).clip(0, 1)
            decay = np.exp(-s["age"][:, None] / 128)
            return stack(focus, ray, ray * focus * clear, s["veil"][:, i, j]) * decay[:, :, None]

        return np.exp(-dist / 1000), view(T, C, 1), view(C, T, -1)

    near, t, c = geometry(s)
    before, pt, pc = geometry(old)
    reach, pre = [np.exp(-n["dist"][:, k, :, :, 0] / 1100).transpose(0, 2, 1) for k in (1, 0)]

    def lanes(i, j):
        # Opponent j watches i's path, other defenders may cover the same point.
        ray = n["ray"][:, i] * live[:, None, None, None, :]
        gaze = n["cone"][:, i] * (1 - n["remain"][:, None, None, None, :] / 2).clip(0, 1)
        watch = ray * gaze
        direct = ray[np.arange(len(ray))[:, None], np.arange(len(i)), :, :, j]
        lock = watch[np.arange(len(ray))[:, None], np.arange(len(i)), :, :, j]
        spare = ray.sum(4) - direct
        return stack(direct.mean(3), lock.mean(3), (direct * (spare > 0)).mean(3), (spare > 0).mean(3)).transpose(
            0, 2, 1, 3
        )

    inv = np.c_[np.zeros((len(live), 5)), g["kit"]]
    state = both(np.dstack([n["state"], inv, g["gren"].sum(2) / 3]))

    def location(a, b):
        x = reach[row, :, a].transpose(0, 2, 1)
        y = reach[row, :, b].transpose(0, 2, 1)
        return stack(x, y, x * y, np.abs(x - y))

    path = location(np.broadcast_to(T, (len(live), 25)), np.broadcast_to(C, (len(live), 25)))
    wrong = location(alt[:, T], alt[:, C])
    move = stack((reach - pre)[:, :, T], (reach - pre)[:, :, C], rep(near - before))
    act = actions(n)

    def reaction(v):
        def half(i, j):
            steps, shots = v[:, j, 0], v[:, j, 1]
            fire = v[:, i, 5]
            return stack(steps * fire, shots * fire, v[:, i, 2] * fire, v[:, i, 2] * v[:, i, 4]) * near[:, :, None]

        return rep(np.concatenate([half(T, C), half(C, T)], 2))

    return dict(
        mask=live[:, T] & live[:, C],
        state=state,
        range=rep(stack(near, near**2)),
        path=path,
        wrong=wrong,
        move=move,
        view=rep(np.concatenate([t, c], 2)),
        lag=rep(np.concatenate([pt, pc], 2)),
        lane=np.concatenate([lanes(T, C), lanes(C, T)], 3),
        action=both(act),
        swap=both(act[row, alt]),
        react=reaction(act),
        fake=reaction(act[row, alt]),
        updated=old["age"] > s["age"],
    )


def main():
    with np.load(north("nav")) as f, np.load(orbit("gear")) as g, np.load(lumen("snap")) as a:
        n = dict(f)
        np.testing.assert_array_equal(a["q"], n["q"])
        x = features(n, dict(g), raw(a, "all", 0), raw(a, "all", 32))
    for k, v in x.items():
        print(k, v.shape, flush=True)
        assert np.isfinite(v).all()
    np.savez(store("field"), **{k: v.astype("f") if v.ndim > 2 else v for k, v in x.items()})


if __name__ == "__main__":
    main()
