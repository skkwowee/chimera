"""Features conditional on each possible next gun kill, computed at the landmark."""

import numpy as np
from crocoiteeuclasenovadata16 import OUT, RAY, degrees, events, load, rotate
from crocoiteeuclaseopalinerace16 import order, truth


def path(key):
    return OUT / ("crocoiteeuclasepearl" + key + "-local.npz")


def main():
    b, z, d, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    q, i, k = np.where(b["mask"])
    j = 5 * (1 - i // 5) + k
    victim, gun, times, _, tie = order(b)
    label, _, valid = truth(b)
    ix = np.full(b["mask"].shape, -1)
    ix[q, i, k] = np.arange(len(i))
    hit = np.flatnonzero(valid & (times[:, 0] < 128))
    selected = ix[hit, victim[hit, 0], gun[hit, 0] % 5]
    assert (selected >= 0).all()
    assert np.array_equal(q[selected], hit)
    live = b["alive"]
    slots = np.arange(10)
    team = i[:, None] // 5 == slots // 5
    ally = team & (slots != i[:, None]) & live[q]
    enemy = (~team) & (slots != j[:, None]) & live[q]
    prev = z["x"][s, 1]
    current = z["view"][s, 3]
    a = degrees(x)
    ready = x[:, :, 14] <= 0
    aim = np.exp(-a / 25) * ready[:, :, None]
    with np.load(RAY) as f:

        def expand(key):
            ray = np.zeros_like(current, dtype=float)
            ray[q, i, j] = f[key][q, i, k] @ np.array([0.45, 0.35, 0.2])
            return ray

        future = expand("instant")
        reverse = expand("reverse")
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    wrong = rotate(live)

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    def near(u, v):
        return np.exp(-norm(u - v) / 750)

    delta = x[:, :, :3] - prev[:, :, :3]
    speed = norm(delta) / 65
    dist = norm(x[q, i, :3] - x[q, j, :3])
    shooter = x[q, j]
    target = x[q, i]

    def max0(x):
        return x.max(1)

    base = np.c_[
        np.ones(len(i)),
        i < 5,
        b["killer"][q] == i,
        b["killer"][q] == j,
        ally.sum(1) / 4,
        enemy.sum(1) / 4,
        target[:, 5] / 100,
        shooter[:, 5] / 100,
        target[:, 7] / 4500,
        shooter[:, 7] / 4500,
        np.log1p(dist / 500),
        np.exp(-dist / 600),
        aim[q, i, j] * current[q, i, j],
        aim[q, j, i] * current[q, j, i],
        shooter[:, 14] > 0,
        target[:, 14] > 0,
    ]

    def cover(u, ray, angle):
        edge = near(x[q, :, :3], x[q, u, None, :3]) * ally
        near_i = near(x[q, :, :3], target[:, None, :3]) * ally
        toward = angle[q, :, u] * ray[q, :, u] * ally
        back = angle[q, u] * ray[q, u] * ally
        return np.c_[
            max0(edge),
            max0(near_i),
            max0(toward),
            toward.sum(1),
            max0(back),
            back.sum(1),
            max0(near_i * toward),
            max0(edge * back),
            max0(ray[q, :, u] * ally),
            max0(ray[q, u] * ally),
        ]

    def cues(end, swap=False):
        v = []
        for key in ("step", "shot", "give"):
            flag = count(key, end - 16, end) > 0
            if swap:
                flag = flag[np.arange(len(live))[:, None], wrong]
            signal = flag[q] * ally
            v.extend(
                [
                    flag[q, i],
                    flag[q, j],
                    max0(signal * future[q, :, j] * aim[q, :, j]),
                    max0(signal * near(x[q, :, :3], shooter[:, None, :3])),
                ]
            )
        return np.stack(v, 1)

    motion = np.c_[
        speed[q, i],
        speed[q, j],
        max0(speed[q] * ally),
        max0(near(x[q, :, :3], shooter[:, None, :3]) * ally) - max0(near(prev[q, :, :3], prev[q, j, None, :3]) * ally),
    ]
    out = dict(
        q=q,
        i=i,
        j=j,
        k=k,
        selected=selected,
        hit=hit,
        branch=label[hit],
        lag=times[hit, 0],
        base=base,
        motion=motion,
        now=cover(j, current, aim),
        project=cover(j, future, aim),
        prior=cover(j, z["view"][s, 0], np.exp(-degrees(prev) / 25) * (prev[:, :, 14, None] <= 0)),
        wrong=cover(wrong[q, j], future, aim),
        reverse=cover(j, reverse, aim),
        cue=cues(-1),
        old=cues(-33),
        peer=cues(-1, True),
    )
    print(len(q), len(hit), np.bincount(label[hit]), tie.sum())
    np.savez(path("data"), **out)


if __name__ == "__main__":
    main()
