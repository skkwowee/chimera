"""Hold poses fixed and remove one player at a time. These are resource proxies."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasevoilefuture16 import OUT, read, spool
from crocoiteeuclasevoilefuture16 import store as voile


def store(k):
    return OUT / ("crocoiteeuclaseserge" + k + "-local.npz")


def main():
    o = read("data", spool)
    ray = read("ray", spool)
    g = read("grid", voile)
    ix = g["ix"]
    live = o["live"][ix]
    path = o["path"][ix, -1]
    kit = o["kit"][ix]
    hp = o["x"][ix, -1, :, 0] / 100
    gear = o["gear"][ix]
    side = np.arange(10) // 5
    opponent = side[:, None] != side
    clear = ray["wall"][ix] & ~ray["smoke"][ix] & opponent
    aim = np.exp(-ray["angle"][ix] / 15) * (1 - ray["flash"][ix] / 2).clip(0, 1)[:, :, None]
    movement = (o["x"][ix, -1, :, 2:5] - o["x"][ix, -2, :, 2:5]) * 8
    gap = o["bomb"][ix, None] - o["x"][ix, -1, :, 2:5]
    closing = (movement * gap).sum(2) / np.linalg.norm(gap, axis=2).clip(1)

    def score(active, dist):
        slack = 41 - o["age"][ix, None] / 64 - (dist - 60).clip(0) / 230 - np.where(kit, 5, 10)
        access = np.where(active, slack, -30)
        reach = active * np.exp(-dist / 500)
        danger = clear * aim * active[:, :, None] * active[:, None, :]
        solo = (danger.max(1) * reach).max(1)
        choices = []
        for half in [slice(0, 5), slice(5, 10)]:
            route = reach[:, half]
            top = np.sort(route, axis=1)
            guard = danger[:, half]
            best = guard.max(1)
            choices.append(
                np.c_[
                    top[:, -1],
                    top[:, -2],
                    (route * hp[:, half]).max(1),
                    (route * gear[:, half]).max(1),
                    best.sum(1),
                    (best * reach).sum(1),
                    np.sort(guard, axis=1)[:, -2].sum(1),
                ]
            )
        times = np.sort(access[:, 5:], axis=1)
        return np.c_[choices[0] - choices[1], times[:, -2:].clip(-8, 10) / 10, times[:, -1] < 0, solo].astype(float)

    out = {}
    for name, dist in [("current", path), ("moving", (path - 0.5 * closing.clip(-230, 230)).clip(0))]:
        base = score(live, dist)
        out[name + "base"] = base
        delta = []
        for j in range(10):
            changed = live.copy()
            changed[:, j] = False
            delta.append(base - score(changed, dist))
        out[name] = np.stack(delta, axis=1)
        np.testing.assert_allclose(out[name][~live], 0)
    out["alt"] = rotate(live)
    np.savez(store("remove"), **out)


if __name__ == "__main__":
    main()
