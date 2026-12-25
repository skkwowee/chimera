"""Uniform team summaries, health dispersion and focused damage. Development only."""

import numpy as np
from gapfresh16 import rotate
from worldpooltrade16 import main as run


def ablate(models, aggregate, desc, health, row, p, q, after, hp):
    n = len(after)
    uniform = models["uniform"][0]
    count = after.reshape(n, 2, 5).sum(2)

    def net(z):
        return z[:, 0] - z[:, 1]

    def teams(z):
        return z.reshape(n, 2, 5).sum(2)

    def edges(z):
        return np.bincount(row, weights=z * np.where(p < 5, 1.0, -1.0), minlength=n)

    def players(slot, z):
        return np.bincount(row * 10 + slot, z, minlength=n * 10).reshape(n, 10)

    live = count.clip(1)
    mean = teams(hp) / live
    variance = (teams(hp**2) / live - mean**2).clip(0)
    low = teams(after & (hp <= 0.35))
    minimum = np.where(after, hp, 1.0).reshape(n, 2, 5).min(2)
    hit = desc[:, 2]
    received = players(q, hit)
    dealt = players(p, hit)
    np.testing.assert_allclose(teams(received), teams(dealt)[:, ::-1])
    np.testing.assert_allclose(net(teams(hp)), health[:, 0], atol=1e-6)
    np.testing.assert_allclose(edges(hit) / (live.prod(1)), uniform[:, 5], atol=1e-7)
    # Count unordered pairs of teammates damaging a common target in 32 ticks.
    focus = -net(teams(received * (received - 1) / 2))
    spread = net(teams(dealt * (dealt - 1) / 2))
    damage = np.c_[edges(hit), focus, spread]
    counts = np.c_[net(count), net((count == 1).astype(float))]
    controlled = np.c_[uniform, counts]
    # Subtract the opponent team average before matching a target's HP to pressure.
    peer = rotate(after)

    def vulnerable(slot):
        residual = mean[row, slot // 5] - hp[row, slot]
        return np.c_[edges(residual * desc[:, 0]), edges(residual * hit)]

    paired = vulnerable(q)
    swapped = vulnerable(peer[row, q])
    shape = np.c_[net(variance), net(low), net(minimum)]
    full = np.c_[controlled, shape, damage]
    fields = {
        "uniform": uniform,
        "controlled": controlled,
        "health": np.c_[health, counts],
        "team": np.c_[health, counts, uniform[:, [6, 7]]],
        "noHit": np.delete(controlled, 5, axis=1),
        "noMotion": np.delete(controlled, [7, 8, 9], axis=1),
        "shape": np.c_[controlled, shape],
        "variance": np.c_[controlled, net(variance)],
        "low": np.c_[controlled, net(low)],
        "mean": np.c_[controlled, net(mean)],
        "total": np.c_[controlled, edges(hit)],
        "damage": np.c_[controlled, damage],
        "focus": np.c_[controlled, focus],
        "full": full,
        "vulnerable": np.c_[controlled, paired],
        "swapped": np.c_[controlled, swapped],
        "joint": np.c_[full, paired],
        "wrong": np.c_[full, swapped],
    }
    return {name: (x, 30) for name, x in fields.items()}


if __name__ == "__main__":
    run(ablate, "worldpoolhp16", reference="controlled")
