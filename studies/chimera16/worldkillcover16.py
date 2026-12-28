"""Live teammate alignment against a potential trader. Development only."""

from functools import partial

import numpy as np
from worldkillrhythm16 import main, pose, rhythm, trigger


def cover(q, current, matched, peer, u, i, j, players, lag, bolt, rifle, features, context):
    base = features["family"]
    aim = np.zeros((len(q), 10, 10))
    line = np.zeros_like(aim, dtype=bool)
    aim[u, i, j] = base[:, 19]
    line[u, i, j] = (base[:, 17] > 0) & matched[u]
    np.testing.assert_allclose(aim[u, i, j] * line[u, i, j], base[:, 20] * matched[u], atol=1e-6)
    ammo = current[:, :, 8]
    loaded = (ammo > 0) & (current[:, :, 9] == 0) & players
    low = (ammo >= 1) & (ammo <= 5)
    sniper = bolt & (lag <= 32)
    slots = np.arange(10)

    def support(a, b):
        eligible = loaded[u] & (slots // 5 == a[:, None] // 5) & (slots != a[:, None])
        lane = line[u, :, b] & eligible
        exact = (aim[u, :, b] * lane).max(1)
        wrong = (aim[u, :, peer[u, b]] * lane).max(1)
        return lane.any(1), exact, wrong

    forward, focus, other = support(i, j)
    backward, guard, alt = support(j, i)
    trade = (base[:, 7] > 0) & matched[u]
    assert np.unique(u[trade]).size == matched.sum()
    for name, cond in [("all", trade), ("low", trade & low[u, j]), ("sniper", trade & sniper[u, j])]:
        for deg in (5, 10):
            protected = cond & (guard >= np.exp(-deg / 16))
            print(
                name,
                deg,
                "reads, covered, covered with trader line",
                *[np.unique(u[m]).size for m in (cond, protected, protected & line[u, i, j])],
                flush=True,
            )
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "family")}
    lane = np.c_[base, forward, backward]
    flags = np.c_[low[u, i], low[u, j], sniper[u, i], sniper[u, j]]

    def cross(x, y):
        return np.c_[lane, flags, x, y, flags * np.c_[x, y, x, y]]

    bank.update(
        lane=lane,
        aim=np.c_[lane, focus, guard],
        wrong=np.c_[lane, other, alt],
        flags=np.c_[lane, flags, focus, guard],
        cover=cross(focus, guard),
        swap=cross(other, alt),
    )
    tests = [
        ("lane", "family"),
        ("aim", "lane"),
        ("aim", "wrong"),
        ("aim", "family"),
        ("cover", "family"),
        ("cover", "flags"),
        ("cover", "swap"),
        ("flags", "aim"),
    ]
    values = [("cover", "direct"), ("cover", "family"), ("aim", "direct")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(
            trigger,
            pose=partial(pose, history=True, extension=partial(rhythm, extension=cover)),
            output="worldkillcover16",
        ),
        edges=True,
    )
