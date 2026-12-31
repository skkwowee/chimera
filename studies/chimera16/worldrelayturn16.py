"""Separate sustained alignment, relative motion and view rotation before an exchange."""

import numpy as np
from worldrelayangle16 import angle, dot, main, rays


def history(d, z, src, rows, idx, i, j, k, helper, focal, a, b, ready, current):
    frame = d.iloc[rows].reset_index(drop=True)
    context = [current]
    aligned = ready & (a <= 10)
    sustained = aligned.copy()
    actual = []
    mirror = []
    motion = []
    for tick in (16, 24):
        x = z["x"][src][:, z["off"] == tick][:, 0]
        assert (x[idx[:, None], np.column_stack([i, j, k]), 5] > 0).all()
        clock = (z["tick"][src] + tick - z["start"][src]) / 64
        wall, screen = rays(frame, x, clock)
        eye = x[idx, j, :3].astype(float)
        eye[:, 2] += 64 - 18 * x[idx, j, 11]

        def bearing(slot, x=x, eye=eye):
            v = x[idx, slot, :3].astype(float) - eye
            v[:, 2] += 45 - 14 * x[idx, slot, 11]
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        h, f = bearing(i), bearing(k)
        yaw, pitch = np.deg2rad(x[idx, j, 3:5].astype(float)).T
        old = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        reflected = 2 * dot(old, f)[:, None] * f - old
        np.testing.assert_allclose(dot(old, f), dot(reflected, f), atol=1e-10)
        ok = x[idx, j, 14] < 0.1
        prev = angle(old, h)
        frozen = angle(old, helper)
        rotation = frozen - a
        movement = prev - frozen
        np.testing.assert_allclose(movement + rotation, prev - a, atol=1e-9)
        sustained &= ok & (prev <= 10)
        context.extend(
            [ok, ok & wall[idx, j, i] & ~screen[idx, j, i], np.exp(-angle(old, f) / 16), np.exp(-angle(h, f) / 16)]
        )
        motion.append(ok * np.tanh(movement / 10))
        for out, v in [(actual, old), (mirror, reflected)]:
            gain = angle(v, helper) - a
            relative = gain - (angle(v, focal) - b)
            out.extend(
                [ok * np.exp(-angle(v, h) / 16), ok * ready * np.tanh(gain / 10), ok * ready * np.tanh(relative / 10)]
            )
    # Last loop is the most recent 125 ms interval.
    turn = aligned & ok & (prev > 10) & (rotation >= 5)
    shift = turn & (angle(old, focal) < frozen) & (a < b)
    group = np.select(
        [sustained, shift, turn, aligned], ["sustained", "switch", "turn", "other_aligned"], default="outside"
    )
    baseline = np.column_stack(context)
    move = np.column_stack([baseline, *motion])
    opts = dict(
        current=current,
        context=baseline,
        motion=move,
        history=np.column_stack([move, *actual]),
        mirror=np.column_stack([move, *mirror]),
    )
    return opts, group, [("history", v) for v in ("current", "context", "motion", "mirror")]


if __name__ == "__main__":
    main(history, "worldrelayturn16")
