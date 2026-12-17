"""Does earlier teammate motion predict a subsequent turn away from the next hitter?"""

import numpy as np
from firstrike16 import I, J, design, main
from history16 import DEST
from social16 import peer_index


def view(x):
    y, p = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    return np.stack([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)], -1)


def batch(h):
    a, b, c = h[:, -3], h[:, -2], h[:, -1]
    live = c[..., 5] > 0
    # D is J, candidate hitter B is I. A ranges over the other four teammates of B.
    mates = I[:, None] // 5 * 5 + (I[:, None] + np.arange(1, 5)) % 5
    eligible = live[:, mates]
    idx = peer_index(np.pad(eligible.reshape(-1, 4), ((0, 0), (0, 6))))[:, :4].reshape(eligible.shape)
    assert (idx < 4).all()
    np.testing.assert_array_equal(eligible, np.take_along_axis(eligible, idx, 2))
    delta = b[:, None, :, :3] - b[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=-1).clip(min=1)
    bearing = delta / dist[..., None]
    va, vb, vc = map(view, (a, b, c))

    def sequence(before, after, move):
        # Evaluate both headings against the same midpoint geometry.
        def align(v):
            return np.exp(8 * ((bearing * v[:, :, None]).sum(-1).clip(-1, 1) - 1))

        change = align(after) - align(before)
        toward = change[:, J[:, None], mates].clip(min=0) * eligible
        away = (-change[:, J, I]).clip(min=0)
        direction = bearing[:, J[:, None], mates]

        def score(motion):
            lateral = motion - (motion * direction).sum(-1, keepdims=True) * direction
            return (toward * (np.linalg.norm(lateral, axis=-1) / 120).clip(0, 1)).max(2)

        moves = move[:, mates]
        shuffled = np.take_along_axis(moves, idx[..., None], 2)
        return away, toward.max(2), score(moves), score(shuffled)

    away, toward, real, rot = sequence(vb, vc, b[..., :3] - a[..., :3])
    earlier, prior, reverse, _ = sequence(va, vb, c[..., :3] - b[..., :3])
    speed = np.linalg.norm(c[..., :3] - b[..., :3], axis=2) / 120
    return np.stack(
        [speed[:, I], speed[:, J], away, toward, away * toward, earlier, prior, earlier * prior, real, rot, reverse], -1
    )


def builder(h):
    valid, features = design(h)
    extra = np.concatenate([batch(h[i : i + 512]) for i in range(0, len(h), 512)])
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    base = np.dstack([features["social"], hit[:, I, J], hit[:, J, I], extra[..., :8]]).astype(np.float32)
    recipes = {"state": base}
    for key, k, away in (("motion", 8, 2), ("rotated", 9, 2), ("reverse", 10, 5)):
        value = extra[..., k]
        recipes[key] = np.dstack([base, value, value * extra[..., away], value * features["direct"][..., 10]]).astype(
            np.float32
        )
    return valid, recipes


if __name__ == "__main__":
    main(builder, "draw")
