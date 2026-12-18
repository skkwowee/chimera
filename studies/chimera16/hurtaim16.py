"""Forecast who hurts whom after hidden gunfire, with and without ally damage."""

import numpy as np
from bearingscore16 import main as score
from firstrike16 import I, J, main
from history16 import DEST, OUT
from sightmemory16 import recipes
from social16 import peer_index


def builder(h):
    valid, models = recipes(h)
    base = models["memory"]
    del models
    v = np.load(OUT / "pastview-local.npz")["possible"]
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:]
    peer = peer_index(h[:, -1, :, 5] > 0)
    yaw, pitch = np.deg2rad(h[:, -9:, :, 3:5]).transpose(3, 0, 1, 2)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    row = np.arange(len(h))[:, None]
    core = [base]
    extras = {k: [] for k in ("after", "before", "swap")}
    for a, b in ((I, J), (J, I)):
        # Latest gunfire with at least half a second of subsequent history.
        t = np.where(shots[:, :3, b] > 0, np.arange(5, 8)[None, :, None], 0).max(1)
        time = t.clip(min=5)
        cue = valid & (t > 0) & ~v[row, time, a, b] & ~v[row, time - 1, a, b]
        damage = hit[row, time - 5, b]
        self_hit = hit[row, time - 5, b, a] > 0
        ally = (damage.sum(2) > self_hit) & cue
        delta = h[row, time - 9, b, :3] - h[row, time - 9, a, :3]
        dist = np.linalg.norm(delta, axis=2)
        delta /= dist[..., None].clip(min=1)

        def align(offset, a=a, time=time, delta=delta):
            return np.exp(12 * ((aim[row, time + offset, a] * delta).sum(-1).clip(-1, 1) - 1))

        start = align(0)
        core.append(
            np.stack(
                [cue, ally, cue * self_hit, cue * start, cue * np.exp(-dist / 1200), cue * v[row, time + 1, a, b]], -1
            )
        )

        def response(gain, cue=cue, ally=ally):
            return np.stack([gain * cue, gain.clip(min=0) * cue, gain * ally], -1)

        after = response(align(1) - start)
        prior = response(align(-1) - align(-2))
        order = a * 5 + peer[:, b] % 5 if a is I else peer[:, b] * 5 + a % 5
        fake = np.take_along_axis(after, order[..., None], 1)
        np.testing.assert_allclose(fake.sum(1), after.sum(1), atol=1e-5)
        for key, arr in zip(extras, (after, prior, fake), strict=True):
            extras[key].append(arr)
    return valid, {
        "cue": np.dstack(core).astype("f"),
        **{k: np.dstack(core + cols).astype("f") for k, cols in extras.items()},
    }


if __name__ == "__main__":
    main(builder, "hurtaim", horizon=320)
    score("hurtaim", "hurtaim")
