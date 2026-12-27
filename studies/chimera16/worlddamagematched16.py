"""Match pooled motion in direct and damage-mediated round predictions. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worlddamageburst16 import compare, run, study


def matched(
    rows, split, meta, g, use, u, s, v, z, rev, swap, poses, current, base, both, race, total, conv, wins, value_inputs
):
    fields, winner, observed, sign, y = value_inputs
    prior, one = poses
    gap = current[u, v, :2] - current[u, s, :2]
    axis = gap / np.linalg.norm(gap, axis=1).clip(1)[:, None]
    vel = (current[u, s, :3] - prior[u, s, :3]) / 60
    speed = np.linalg.norm(vel[:, :2], axis=1)
    recent = np.linalg.norm(current[u, s, :2] - one[u, s, :2], axis=1) * 16 / 60
    along = (vel[:, :2] * axis).sum(1)
    cross = np.abs(vel[:, 0] * axis[:, 1] - vel[:, 1] * axis[:, 0])
    motion = np.c_[speed, recent, along, cross, np.abs(vel[:, 2]), speed * z[:, 6], along * z[:, 13]]

    def projected(m):
        dot = (m[:, :2] * axis).sum(1)
        lat = m[:, 0] * axis[:, 1] - m[:, 1] * axis[:, 0]
        return dot, lat

    peer = vel[swap]
    # Keep the real speed and reassign direction only when a teammate is moving.
    alt_dir = np.where(
        (speed[swap] > 0.01)[:, None], peer[:, :2] / np.maximum(speed[swap], 0.01)[:, None] * speed[:, None], vel[:, :2]
    )
    dot, lat = projected(alt_dir)
    wrong_dir = np.c_[speed, recent, dot, np.abs(lat), np.abs(vel[:, 2]), speed * z[:, 6], dot * z[:, 13]]

    def relative(m):
        closing, lateral = projected(m - m[rev])
        return np.c_[np.maximum(closing, 0), np.abs(lateral), closing * z[:, 6], np.abs(lateral) * z[:, 13]]

    full = np.c_[motion, relative(vel)]
    wrong = np.c_[wrong_dir, relative(alt_dir)]
    probs = {
        k: race(np.c_[z, both(np.c_[base, mat])]) for k, mat in [("move", motion), ("relative", full), ("swap", wrong)]
    }
    weight = (0.1 + 0.9 * z[:, 6]) * (0.1 + 0.9 * z[:, 13])

    def pool(mat, rich):
        return np.column_stack(
            [total(col * weight * direction) for col in mat.T for direction in ([sign, 1.0] if rich else [sign])]
        )

    def loss(pred):
        assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
        return ((pred - y) ** 2)[:, None]

    def direct(mat):
        return loss(expit((winner(mat) * mat).sum(1)))

    def paths(mat):
        co = winner(np.c_[mat, observed])
        raw = (co[:, :-2] * mat).sum(1)
        quiet = expit(raw)
        event = expit(raw[u] + sign * co[u, -2])
        lethal = expit(raw[u] + sign * co[u, -2:].sum(1))
        delta = event - quiet[u] + conv * (lethal - event)
        return {k: loss(quiet + total(p * delta)) for k, p in probs.items()}

    original = paths(fields)
    for rich in (False, True):
        mat = np.c_[fields, pool(full, rich)]
        vals = dict(
            paths(mat),
            direct=direct(mat),
            directMove=direct(np.c_[fields, pool(motion, rich)]),
            plain=wins["direct"],
            old=original["relative"],
            oldMove=original["move"],
        )
        tests = [("relative", k) for k in ("direct", "swap", "move", "old", "plain")] + [
            ("direct", "directMove"),
            ("direct", "plain"),
            ("old", "oldMove"),
            ("old", "plain"),
        ]
        compare(rows, meta, g, use, 0, "rich" if rich else "signed", split, vals, tests, ["winner"])
    print(split, "matched", flush=True)


if __name__ == "__main__":
    run(prefix="worlddamagematched16", at_kill=True, offset=0, burst=partial(study, audit=[], value_extension=matched))
