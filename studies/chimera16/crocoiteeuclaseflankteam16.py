"""Do active teammates and competing targets explain a return?
All geometry and events end at the kill tick."""

import numpy as np
from crocoiteeuclaseflanknet16 import ROOT, experiment, features, sample
from crocoitefeednet16 import degrees

FILE = ROOT / "crocoiteeuclaseflankteam-local.npz"


def make(b):
    z = sample()
    s, v, p = b["s"], b["v"], b["p"][:, None]
    row = np.arange(len(s))[:, None]
    x = z["x"][s, 4]
    alive = x[:, :, 5] > 0
    aim = degrees(x)
    line = z["view"][s, 3]
    focus = line * np.exp(-aim / 15) * (x[:, :, 14, None] <= 0)
    threat = focus.transpose(0, 2, 1)
    hp = x[:, :, 5] / 100
    dist, angle, sight, away, _ = b["now"].transpose(2, 0, 1)

    def wrong(a):
        return np.take_along_axis(a, b["order"][:, :, None], axis=1)

    def pack(cols):
        return np.stack([np.broadcast_to(a, v.shape) for a in cols], 2)

    kit = pack(
        [
            hp[row, p],
            hp[row, v],
            x[row, p, 7] / 4500,
            x[row, v, 7] / 4500,
            x[row, v, 8].clip(0, 30) / 30,
            x[row, v, 9],
            x[row, v, 14] > 0,
            z["veil"][s, 3][row, v, p],
            x[row, p, 14] > 0,
        ]
    )
    state = pack(
        [
            np.log1p(away / 10),
            focus[row, p, v],
            focus[row, v, p],
            line[row, v, p],
            np.exp(-dist / 500),
            np.exp(-angle / 10),
            np.exp(-angle / 10) * np.exp(-dist / 500),
        ]
    )
    other = alive[:, None, :] & (np.arange(10) // 5 == p[:, :, None] // 5) & (np.arange(10) != p[:, :, None])
    friend = alive[:, None, :] & (np.arange(10) // 5 == v[:, :, None] // 5) & (np.arange(10) != v[:, :, None])
    distance = np.linalg.norm(x[row, v, None, :3] - x[:, None, :, :3], axis=3)
    target = pack(
        [
            (focus[row, v] * other).max(2),
            (threat[row, v] * other).max(2),
            (np.exp(-distance / 500) * other).max(2),
            (friend * threat[row, p]).max(2),
            (friend * focus[row, p]).max(2),
            (np.exp(-distance / 500) * friend).max(2),
            other.sum(2) / 4,
        ]
    )
    base = features(b)["move"]
    rich = np.dstack([base, state, kit, target])

    def cues(tag):
        a = b[tag].astype(float)
        return np.concatenate(
            [a[row, v], np.broadcast_to(a[row, p], (*v.shape, 4)) * np.exp(-dist[:, :, None] / 1000)], 2
        )

    pulse = cues("fresh")
    step = pulse[:, :, [0, 4]]
    shots = pulse[:, :, [1, 5]]
    hit = pulse[:, :, [2, 3, 6, 7]]
    return dict(
        gear=np.dstack([base, kit]),
        focus=np.dstack([base, state]),
        team=np.dstack([base, target]),
        core=np.dstack([base, state, kit]),
        rich=rich,
        shuffled=np.dstack([base, state, kit, wrong(target)]),
        step=np.dstack([rich, step]),
        shot=np.dstack([rich, shots]),
        hit=np.dstack([rich, hit]),
        cue=np.dstack([rich, pulse]),
        rotate=np.dstack([rich, wrong(pulse)]),
        old=np.dstack([rich, cues("stale")]),
    )


if __name__ == "__main__":
    experiment(make, FILE)
