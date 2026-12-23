"""Predict all living players' danger before a trade becomes possible.
Track exposure to the same opponent, support and emitted cues across clocks."""

import numpy as np
from crocoiteescrownet16 import OUT, ROOT, degrees, development, events, g, sample, torch, train
from crocoiteescrowscore16 import read

FILE = ROOT / "crocoiteescrowten-danger-local.npz"
NAMES = ["dead", "fast", "kill", "give", "take", "trade", "answered", "shot"]


def prepare(z):
    a = read()
    select = np.flatnonzero(np.isin(a["h"], [0, 16, 32]))
    _, j = np.unique(64 * a["r"][select] + a["h"][select], return_index=True)
    j = select[j]
    s, h, u = a["r"][j], a["h"][j], a["u"][j]
    i = z["i"][s]
    x = z["x"][s, np.searchsorted(z["off"], h)]
    live = x[:, :, 5] > 0
    q, v = np.where(live)
    slot = np.arange(10)
    enemy = slot[:, None] // 5 != slot // 5
    ally = ~enemy & ~np.eye(10, dtype=bool)
    base = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    count = events(z)

    def happened(k, stop):
        return (count(k, h[:, None], np.minimum(end, h + stop)[:, None], base) > 0)[q, v]

    with np.load(OUT / "popfire-local.npz") as f:
        rr, tm, sh, vic, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (sh >= 0) & (vic >= 0) & (sh // 5 != vic // 5)
    b = 100 * rr[valid].astype(np.int64)
    actor = (b + sh[valid]) * 10**7 + tm[valid]
    victim = (b + vic[valid]) * 10**7 + tm[valid]
    kills = np.sort(actor)
    deaths = np.sort(victim)
    back = np.searchsorted(kills, victim) > np.searchsorted(kills, victim - 128)

    # A gun killer is eliminated by an opponent within two seconds.
    def future(arr):
        return (np.searchsorted(arr, base + end[:, None], "right") > np.searchsorted(arr, base + h[:, None], "right"))[
            q, v
        ]

    trade = future(np.sort(actor[back]))
    next_kill = np.r_[kills, 10**18][np.searchsorted(kills, base + h[:, None], "right")]
    next_death = np.r_[deaths, 10**18][np.searchsorted(deaths, next_kill, "right")]
    answered = (next_death <= base + end[:, None])[q, v]
    y = np.c_[
        happened("dead", 128),
        happened("dead", 24),
        happened("kill", 128),
        happened("give", 128),
        happened("take", 128),
        trade,
        answered,
        happened("shot", 16),
    ].astype("f")

    def gather(*cols):
        return np.column_stack([w[q, v] for w in cols])

    frames = []
    for dt in (-16, -8, 0):
        pose = z["x"][s, np.searchsorted(z["off"], h + dt)]
        ray = z["view"][s, np.searchsorted(z["hs"], h + dt)]
        diff = pose[:, :, None, :3] - pose[:, None, :, :3]
        distance = np.linalg.norm(diff, axis=3)
        angle = degrees(pose)
        aim = np.exp(-angle / 10) * ray * (pose[:, :, 14, None] <= 0)
        frames.append((pose, ray, distance, angle, aim))
    past, mid, now = frames
    _, ray, dist, angle, aim = now
    inbound = aim.transpose(0, 2, 1)
    close = np.exp(-dist / 650) * live[:, None, :]
    shadow = z["veil"][s, np.searchsorted(z["hs"], h)]
    core = np.c_[
        v < 5,
        h[q],
        v == i[q],
        v == u[q],
        v // 5 == u[q] // 5,
        x[q, v, 5:8],
        x[q, v, 8].clip(0, 30),
        x[q, v, 14] > 0,
        gather(
            (close * ally).max(2),
            (close * enemy).max(2),
            ray.sum(2),
            ray.sum(1),
            aim.max(2),
            inbound.max(2),
            shadow.sum(2),
            shadow.sum(1),
        ),
    ]

    def peak(*cols):
        return gather(*(w.max(2) for w in cols))

    support = aim.sum(1)[:, None, :] - aim
    graph = peak(
        inbound * (1 - aim),
        aim * (1 - inbound),
        support * inbound,
        support * aim,
        inbound * close,
        aim * close,
        ray * np.exp(-angle / 30),
        inbound * x[:, None, :, 5] / 100,
        aim * x[:, None, :, 5] / 100,
        inbound * x[:, None, :, 7] / 4500,
        aim * (x[:, None, :, 14] > 0),
        ray * np.exp(-angle / 2),
    )

    def dynamics(old):
        pose, was, _, _, prior = old
        opp = prior.transpose(0, 2, 1)
        return np.c_[
            gather(np.linalg.norm(pose[:, :, :3] - x[:, :, :3], axis=2)),
            peak(
                aim * prior,
                inbound * opp,
                (aim - prior).clip(0),
                (inbound - opp).clip(0),
                ray & ~was,
                opp * (1 - inbound),
                prior * support,
            ),
        ]

    motion = np.c_[dynamics(past), dynamics(mid)]

    def cue(k):
        cur = count(k, h[:, None] - 8, h[:, None], base)
        pre = count(k, h[:, None] - 16, h[:, None] - 8, base)
        source = cur[:, None, :] > 0
        power = source * np.exp(-dist / (800 if k == "step" else 1600))
        return gather(
            cur,
            pre,
            (power * enemy).sum(2),
            (power * ally).sum(2),
            (power * enemy * ~ray).sum(2),
            (source * inbound).max(2),
            (source * aim).max(2),
        )

    noise = np.c_[cue("shot"), cue("step")]
    damage = np.c_[cue("take"), cue("give")]
    _, j, b, n = np.unique(q * 2 + v // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = j[b] + (np.arange(len(v)) - j[b] + 1) % n[b]

    def design(mode):
        extra = np.c_[
            graph * (mode != "basic"),
            motion * (mode not in ("still", "basic")),
            noise * (mode not in ("mute", "basic")),
            damage * (mode != "basic"),
        ]
        return np.c_[core, extra[peer] if mode == "peer" else extra].astype("f")

    return dict(s=s, h=h, u=u, q=q, v=v, y=y), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    r = a["s"][a["q"]]
    print(len(r), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "basic", "still", "mute", "peer", "direct"):
            if split != "strict" and mode == "direct":
                continue
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            p = train(design(mode), y, tr[:, r], te[:, r])
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
