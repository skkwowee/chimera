"""Forecast damage from pre/post turn alignment to an enemy seen by a teammate."""

import numpy as np
from firstrike16 import I, J, main
from history16 import OUT
from sightmemory16 import recipes
from social16 import peer_index


def builder(h):
    valid, models = recipes(h)
    base = models["memory"]
    del models
    v = np.load(OUT / "pastview-local.npz")["possible"]
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    v &= side[:, None] != side
    peer = peer_index(live)
    yaw, pitch = np.deg2rad(h[:, -9:, :, 3:5]).transpose(3, 0, 1, 2)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    # Latest new team sight after a full second without team sight, with room for a reaction.
    team = v.any(2)
    candidate = team[:, 2:8] & ~team[:, 1:7] & ~team[:, :6]
    t = np.where(candidate, np.arange(2, 8)[None, :, None], -1).max(1)
    row = np.arange(len(h))[:, None]
    core = [base]
    extras = {k: [] for k in ("after", "before", "swap")}
    for a, b in ((I, J), (J, I)):
        time = t[:, b].clip(min=2)
        cue = (t[:, b] >= 2) & ~v[row, time, a, b] & valid
        delta = h[row, time - 9, b, :3] - h[row, time - 9, a, :3]
        delta /= np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)

        def error(offset, time=time, a=a, delta=delta):
            return np.arccos((aim[row, time + offset, a] * delta).sum(-1).clip(-1, 1)) / np.pi

        start = error(0)
        turn = start - error(1)
        prior = error(-2) - error(-1)
        direct = v[row, time + 1, a, b]
        shared = np.stack([cue, cue * (8 - time) / 6, cue * start, cue * direct], -1)
        core.append(shared)
        z = np.stack([turn, turn.clip(min=0), error(1) < 0.06], -1) * cue[..., None]
        old = np.stack([prior, prior.clip(min=0), error(-1) < 0.06], -1) * cue[..., None]
        # Keep main cue and geometry fixed. Reassign the response block to another enemy.
        order = a * 5 + peer[:, b] % 5 if a is I else peer[:, b] * 5 + a % 5
        shuffled = np.take_along_axis(z, order[..., None], 1)
        np.testing.assert_allclose(z.sum(1), shuffled.sum(1), atol=1e-5)
        for key, arr in zip(extras, (z, old, shuffled), strict=True):
            extras[key].append(arr)
    return valid, {
        "cue": np.dstack(core).astype("f"),
        **{k: np.dstack(core + cols).astype("f") for k, cols in extras.items()},
    }


if __name__ == "__main__":
    main(builder, "allybearing", horizon=320)
