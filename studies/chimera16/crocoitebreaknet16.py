"""Both directions at a fresh gunshot. Actor v is the potential
disengager. Observer p is the enemy whose sightline may disappear."""

import numpy as np
from crocoitebreakray16 import FILE as RAYS
from crocoitebreakray16 import at, degrees, development, events, sample
from crocoitebreaksim16 import FILE as SIM
from crocoitereliefprior16 import ROOT, fit, g, torch

FILE = ROOT / "crocoitebreaknet-path-local.npz"
NAMES = [
    "break16",
    "break32",
    "sustain",
    "reopen",
    "mover",
    "observer",
    "wall",
    "safe",
    "actor",
    "enemy",
    "give",
    "take",
    "dead",
    "kill",
    "reply",
    "fire",
    "covered",
]


def data(z):
    with np.load(RAYS) as f, np.load(SIM) as b:
        for k in ("s", "i", "j"):
            np.testing.assert_array_equal(f[k], b[k])
        s0, i, j, status, out = [f[k] for k in ("s", "i", "j", "status", "out")]
        move = b["move"].reshape(-1, 2, 4, 5)
        side = b["side"].reshape(-1, 2, 3, 3)
    s = np.repeat(s0, 2)
    p = np.column_stack([i, j]).ravel()
    v = np.column_stack([j, i]).ravel()
    shooter = v == z["i"][s]
    row = np.arange(len(s)) // 2
    who = np.arange(len(s)) % 2
    ok16 = status[row, 1] == 0
    ok = status[row, 3] == 0
    close16 = ok16 & ~out[row, 1, who, 0]
    actual, fixed, own, other, wall, _ = out[row, 3, who].T
    lost = ok & ~actual
    mover = lost & ~fixed & ~own & other
    observer = lost & ~fixed & own & ~other
    actor = (status[row, 3] == 3) | (status[row, 3] == np.where(shooter, 1, 2))
    enemy = (status[row, 3] == 3) | (status[row, 3] == np.where(shooter, 2, 1))
    count = events(z)
    base = z["r"][s].astype(np.int64) * 100

    def key(k):
        return (base + k) * 10**7 + z["t"][s]

    def pair(a, b):
        return key(10 * a + b)

    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))

    def after(k, c):
        return count(k, 32, end.clip(32), c) > 0

    hit = count("pair", -1, 0, pair(p, v)) > 0
    pre = count("pair", 0, np.minimum(32, end), pair(p, v)) > 0
    exposure = z["view"][s, 7, :, v].copy()
    safe = lost & ~exposure.any(1)
    friends = z["view"][s, 7, :, p].copy()
    friends[np.arange(len(s)), v] = False
    covered = lost & friends.any(1)
    y = np.c_[
        close16,
        lost,
        close16 & lost,
        close16 & ok & actual,
        mover,
        observer,
        lost & ~wall,
        safe,
        actor,
        enemy,
        after("pair", pair(v, p)),
        after("pair", pair(p, v)),
        after("dead", key(v)),
        after("kill", key(v)),
        after("give", key(v)),
        after("shot", key(v)),
        covered,
    ].astype("f")
    x = at(z, 0)
    prev = at(z, -8)
    angle = degrees(x)
    old = degrees(prev)
    view = z["view"][:, 3]
    aim = view * np.exp(-angle / 10) * (x[:, :, 14, None] <= 0)

    def person(k):
        return np.c_[x[s, k, 5:8], x[s, k, 8].clip(0, 30), x[s, k, 11], x[s, k, 14] > 0]

    def look(a, b):
        return np.c_[angle[s, a, b], np.exp(-angle[s, a, b] / 10), aim[s, a, b]]

    dist = np.linalg.norm(x[s, p, :3] - x[s, v, :3], axis=1)
    core = np.c_[v < 5, shooter, dist, np.exp(-dist / 550), person(p), person(v), look(p, v), look(v, p)]

    def motion(a, b):
        shift = x[s, a, :3] - prev[s, a, :3]
        delta = x[s, b, :3] - x[s, a, :3]
        return np.c_[
            np.linalg.norm(shift, axis=1),
            (shift * delta).sum(1) / dist.clip(1),
            old[s, a, b] - angle[s, a, b],
            z["view"][s, 1, a, b],
            z["view"][s, 2, a, b],
        ]

    pace = np.c_[motion(p, v), motion(v, p)]

    def support(a, b):
        incoming = aim[s, :, a].copy()
        incoming[np.arange(len(a)), b] = 0
        team = (np.arange(10) // 5 == a[:, None] // 5) & (np.arange(10) != a[:, None]) & (x[s, :, 5] > 0)
        gap = np.linalg.norm(x[s, :, :3] - x[s, a, None, :3], axis=2)
        return np.c_[
            incoming.max(1),
            incoming.sum(1),
            view[s, :, a].sum(1),
            team.sum(1),
            (team * np.exp(-gap / 500)).max(1),
            z["veil"][s, 3, :, a].sum(1),
        ]

    allies = np.c_[support(p, v), support(v, p)]

    def cues(names):
        return np.column_stack([count(name, -16, 0, key(k)) for name in names for k in (v, p)])

    damage = cues(("take", "give"))
    audio = cues(("shot", "step"))
    lateral = side.any(1).reshape(len(s), -1)
    forward = move[:, 0].reshape(len(s), -1)
    reverse = move[:, 1].reshape(len(s), -1)

    def design(mode):
        projections = reverse if mode == "reverse" else forward
        if mode == "swap":
            projections = forward[np.arange(len(s)) ^ 1]
        return np.c_[
            core,
            damage,
            pace * (mode != "static"),
            audio * (mode != "mute"),
            allies * (mode != "alone"),
            lateral * (mode not in ("none", "motion")),
            projections * (mode not in ("none", "lateral")),
        ].astype("f")

    return dict(s=s, p=p, v=v, y=y, ok=ok, hit=hit, pre=pre, shooter=shooter), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "motion", "lateral", "reverse", "swap", "mute", "alone", "static", "direct"):
            if split != "strict" and mode in ("static", "direct", "motion", "lateral", "swap"):
                continue
            x = design(mode)
            y = a["y"] if mode != "direct" else a["y"][:, 1:2]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (210, 211)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
