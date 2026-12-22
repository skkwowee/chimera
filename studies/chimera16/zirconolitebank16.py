"""Zirconolite. Revisit a reported gun bearing after moving to help.

For each development injury put 160 hypotheses on the wound
recipient's eye plane. Use only shared friendly poses and anonymous
simulated sound sectors through the decision. At the wound compute
a candidate-specific likelihood, optionally pooled across friends.
At the pause estimate aim and wall access to the frozen hypotheses,
then extrapolate a quarter second or reverse the movement. The
update variants treat later discharges as weak additional evidence
about the same location. This is an optimistic replay assumption.
These hypotheses are internal features only. Do not surface source
estimates as advice. No shooter position or identity is an input.
"""

from pathlib import Path

import numpy as np
from selenitegear16 import development
from selenitegear16 import load as original
from tourmalinitecue16 import D, R, angle, clear, eye, listener, mesh_for, norm, wrap

CACHE = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path.cwd() / "outputs/chimera16"
BANK = CACHE / "zirconolitebank-local.npz"


def load():
    z = original()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def batch(z, idx, scene, extra=None):
    n = len(idx)
    x = z["x"][idx]
    root = x[:, :, 0]
    slot = z["v"][idx] % 5
    wound = root[np.arange(n), slot]
    yaw = np.deg2rad(wound[:, 3, None] + np.repeat(D, len(R)))
    offset = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], 2)
    point = eye(wound)[:, None] + offset * np.tile(R, len(D))[None, :, None]
    size = point.shape[1]

    def wall(origin, target):
        return clear(scene, np.repeat(origin, size, axis=0), target.reshape(-1, 3)).reshape(-1, size)

    prior = (0.08 + 0.92 * wall(eye(wound), point)) * (0.20 + 0.80 * np.exp(-abs(np.repeat(D, len(R))) / 20))
    prior = np.log(prior).astype("f")[:, None, :]
    now = x[:, :, -1].reshape(-1, 15)
    mid = x[:, :, 16].reshape(-1, 15)
    start = root.reshape(-1, 15)
    target = point.repeat(5, 0)
    origin = eye(now)
    shift = origin - eye(mid)
    shift[:, 2] = 0
    shift *= np.minimum(0.85, 75 / norm(shift).clip(1))[:, None]
    facing = []
    lanes = []
    for p in (start, mid, now):
        goal = target - eye(p)[:, None]
        beta = wrap(angle(goal) - p[:, 3, None])
        facing.append(np.exp(-abs(beta) / 20))
    for sign in (0, 1, -1):
        pos = origin + sign * shift
        if sign:
            low = origin - np.array([0, 0, 30], "f")
            ok = clear(scene, origin, pos) & clear(scene, low, low + sign * shift)
            pos[~ok] = origin[~ok]
        lanes.append(wall(pos, target).astype("f"))
    near = np.exp(-norm(goal) / 800)
    head = np.sin(np.deg2rad(beta))
    ahead = np.cos(np.deg2rad(beta))
    pre, half, aim = facing
    open_, forward, back = lanes
    content = np.stack(
        [
            near,
            head,
            ahead,
            aim,
            pre,
            half,
            aim - pre,
            aim - half,
            near * aim,
            open_,
            open_ * near,
            open_ * aim,
            open_ * head,
            forward,
            forward * near,
            forward * aim,
            back,
            back * near,
            back * aim,
        ],
        2,
    )
    cue = z["sound"][idx]

    def likelihood(report, b):
        p = x[:, :, b].reshape(-1, 15)
        diff = target - eye(p)[:, None]
        info = dict(angle=wrap(angle(diff) - start[:, 3, None]), length=norm(diff))
        return listener(info, report.reshape(-1, 12)).reshape(n, 5, -1)

    log = likelihood(cue[:, :, 0, 1], 0)
    step = likelihood(cue[:, :, 0, 0], 0)
    wrong = likelihood(np.roll(cue[:, :, 0, 1], 3, axis=2), 0)
    h = likelihood(cue[:, :, 1:3, 1].any(2), 8)
    late = likelihood(cue[:, :, 3:, 1].any(2), 24)
    victim = (slot[:, None] == np.arange(5)[None, :])[:, :, None]

    def other(a):
        return a.sum(1, keepdims=True) - a

    full = log + 0.72 * other(log)
    evidence = dict(
        prior=log * 0,
        own=log,
        others=0.72 * other(log),
        team=log + 0.72 * other(log * (~victim)),
        pooled=full,
        rotate=log + 0.72 * other(wrong),
        early=full + 0.35 * h.sum(1, keepdims=True),
        update=full + 0.35 * (h + late).sum(1, keepdims=True),
        step=full + 0.20 * step.sum(1, keepdims=True),
        later=late + 0.72 * other(late),
    )
    if extra is not None:
        evidence = extra(log, full, likelihood, cue)
    result = {}
    for k, v in evidence.items():
        p = (v + prior).reshape(-1, size)
        p = np.exp(p - p.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        a = np.einsum("ij,ijk->ik", p, content)
        result["beam_" + k] = np.c_[a, p.max(1), (p**2).sum(1)].reshape(n, 5, -1).astype("f")
    return result


def main():
    z = original()
    arena = development()[0]["map"].to_numpy()[z["r"]]
    out = {k: z[k] for k in ("r", "tick", "v", "exact")}
    for name in np.unique(arena):
        scene, mesh, tri = mesh_for(name)
        ids = np.flatnonzero(arena == name)
        for idx in np.array_split(ids, (len(ids) + 511) // 512):
            for k, v in batch(z, idx, scene).items():
                if k not in out:
                    out[k] = np.zeros((len(arena), 5, v.shape[2]), "f")
                out[k][idx] = v
                assert np.isfinite(v).all()
        print(name, len(ids), flush=True)
        del scene, mesh, tri
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(out)
            for k, v in out.items():
                np.testing.assert_array_equal(v, f[k])
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
