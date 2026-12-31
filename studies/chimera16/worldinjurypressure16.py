"""Broaden confirmed cover to include return fire. Spectator development only."""

from functools import partial

import numpy as np
from worldinjurybrake16 import data, evaluate, score_models, test
from worldlinkorder16 import degrees, rays, rotate


def pressure(d, z, ix, t, cover, event, a, b, x, now, prev, log, quiet, bank, tasks, *, extension=None):
    n = len(d)
    r = np.arange(n)
    shots = np.zeros((n, 10), bool)
    for i, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, _, gun, kind, _ = log[lo:hi].T
        use = (tick > t[i] - cover[i]) & (tick <= t[i]) & (gun == 1) & (kind == 2) & (s >= 0) & (s < 10)
        shots[i, s[use].astype(int)] = True
    np.testing.assert_array_equal(quiet, ~shots[r, b])
    for group in (quiet, ~quiet):
        print("quiet or fired", group.sum(), {k: v[group].sum() for k, v in tasks.items()})
    wall, fog = rays(d, now, (t - z["start"][ix]) / 64)
    live = now[:, :, 5] > 0
    assert (live[r, a] & live[r, b]).all()
    ally = live & (np.arange(10) // 5 == b[:, None] // 5) & (np.arange(10) != b[:, None])
    clear = wall & ~fog & (now[:, :, 14, None] < 0.1)
    exposed = clear[r, a] & ally
    threat = clear[r, :, a] & ally
    angles = np.exp(-degrees(now) / 16)
    base = np.c_[
        bank["motion"], ~quiet, shots[r, a], ally.sum(1) / 4, live.sum(1) / 10, now[r, a, 14] > 0.1, now[r, b, 14] > 0.1
    ]
    support = np.c_[
        base, exposed.any(1), (threat * angles[r, :, a]).max(1), (shots & ally).any(1), (shots & threat).any(1)
    ]

    def gaze(source):
        frozen = now.copy()
        frozen[r, a, 3:5] = source
        g = np.exp(-degrees(frozen)[r, a] / 16)
        return np.c_[g[r, b], (g * exposed).max(1), (g * exposed * shots).max(1)]

    current = gaze(now[r, a, 3:5])
    prior = gaze(prev[r, a, 3:5])
    peer = rotate(live)[r, a]
    wrong = gaze(now[r, peer, 3:5])
    print("exposed, firing, swappable", exposed.any(1).sum(), (shots & exposed).any(1).sum(), (peer != a).sum())
    models = dict(
        nofire=np.delete(base, bank["motion"].shape[1], axis=1),
        base=base,
        support=support,
        aim=np.c_[support, current],
        switch=np.c_[support, current, current - prior],
        frozen=np.c_[support, prior],
        peer=np.c_[support, wrong],
    )
    assert all(np.isfinite(m).all() for m in models.values())
    if extension is not None:
        return extension(d, z, ix, t, cover, a, b, x, now, prev, log, quiet, models, clear, shots)
    pairs = (
        [(k, "rate") for k in models]
        + [(k, "base") for k in models if k != "base"]
        + [("switch", "aim"), ("aim", "support"), ("aim", "frozen"), ("aim", "peer")]
    )
    score_models(d, t, cover, event, models, tasks, pairs, "worldinjurypressure16")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(test, extension=pressure)))
