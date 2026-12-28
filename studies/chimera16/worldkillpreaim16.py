"""Pre-aim at the first sampled open strafe position. Development only."""

from functools import partial

import numpy as np
from competition16 import degrees
from worldkillaccess16 import main, pose, prepare, trigger


def preaim(current, prior, past, offsets, bank, context, possible, corner, speed, idx, u, i, j, peer, options, grid):
    assert np.isfinite(offsets).all()
    base = bank["family"]
    eye = current[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * current[:, :, 11]
    body = current[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * current[:, :, 11]

    def angle(delta, state):
        yaw, pitch = np.deg2rad(state[u, i, 3:5]).T
        v = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
        dot = (v * delta).sum(1) / np.linalg.norm(delta, axis=1).clip(1)
        return np.rad2deg(np.arccos(dot.clip(-1, 1)))

    delta = body[u, j] - eye[u, i]
    frozen = angle(delta, current)
    np.testing.assert_allclose(frozen, degrees(current)[u, i, j], atol=1e-5)
    rays = grid[:, 3:5]
    valid = rays.any((1, 2))
    # Resolve simultaneous openings by a fixed direction order independent of aim.
    first = rays.transpose(0, 2, 1).reshape(len(u), 6).argmax(1)
    time = first // 2
    shift = offsets[u, i, 3 + first % 2, time]
    assert (np.linalg.norm(shift, axis=1) <= np.array([50, 100, 200])[time] + 0.001).all()
    assert np.array_equal(valid, corner > 0)
    projected = delta - shift
    correct = angle(projected, current)
    wrong = angle(body[u, peer[u, j]] - eye[u, i] - shift, current)
    mirror = angle(delta + shift, current)
    previous = angle(projected, past)
    yaw, pitch = np.deg2rad(prior[u, i, 3:5]).T
    v = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
    turn = angle(v, past)
    trend = (previous - angle(projected, prior)).clip(-30, 30) / 30
    for name, x in [("frozen", frozen), ("projected", correct), ("wrong", wrong)]:
        m = valid & (base[:, 7] > 0)
        print(
            name,
            "eligible trade edges, reads, reads within 5/10/20 deg",
            m.sum(),
            len(np.unique(u[m])),
            *[len(np.unique(u[m & (x <= a)])) for a in [5, 10, 20]],
            flush=True,
        )

    def weight(x):
        return np.exp(-x / 16) * valid

    lane = np.c_[base, possible, corner]
    common = np.c_[lane, valid, valid * np.array([0.25, 0.5, 1.0])[time]]
    aim = np.c_[common, weight(correct)]
    motion = np.c_[aim, turn.clip(0, 30) / 30 * valid]
    bank.update(
        lane=lane,
        time=common,
        aim=aim,
        origin=np.c_[common, weight(frozen)],
        wrong=np.c_[common, weight(wrong)],
        mirror=np.c_[common, weight(mirror)],
        past=np.c_[common, weight(previous)],
        motion=motion,
        trend=np.c_[motion, trend * valid],
        magnitude=np.c_[motion, abs(trend) * valid],
    )
    tests = [("aim", k) for k in ("family", "lane", "time", "origin", "wrong", "mirror", "past")] + [
        ("time", "lane"),
        ("trend", "motion"),
        ("trend", "magnitude"),
        ("trend", "aim"),
        ("trend", "lane"),
    ]
    values = [("aim", "direct"), ("aim", "lane"), ("trend", "direct"), ("trend", "aim")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(
            trigger,
            pose=partial(pose, history=True, extension=partial(prepare, extension=preaim, capture=True)),
            output="worldkillpreaim16",
        ),
        edges=True,
    )
