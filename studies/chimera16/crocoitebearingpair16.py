"""Estimate the next four seconds of pair interaction from screened
positions. Restrict baseline to roster, kill roles and own state. Allied
reports and current enemy positions are separate spectator controls."""

import numpy as np
from crocoitebearingcache16 import FILE as CACHE
from crocoitebearingmemory16 import FILE as HISTORY
from crocoitefeednet16 import ROOT, development, events, fit, g, k, sample, torch

FILE = ROOT / "crocoitebearingpair-interactions-local.npz"


def data(z):
    with np.load(HISTORY) as f:
        a = dict(f)
    q, w, p, s = [a[t] for t in ("q", "w", "p", "s")]
    u = s[q]
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    assert not z["view"][u, 3, w].any()
    base = z["r"][u].astype(np.int64) * 100
    tick = z["t"][u]
    stop = np.minimum(256, np.minimum(z["remaining"][u], z["plant"][u] - tick - 1))
    log = np.r_[k.events()["pair"], 10**18]

    def damage(i, j):
        key = (base + i * 10 + j) * 10**7 + tick
        lag = log[np.searchsorted(log, key, "right")] - key
        return np.where(lag <= stop, lag, 999)

    give, take = damage(w, p), damage(p, w)
    lag = np.minimum(give, take)
    key = (100 * z["r"].astype(np.int64) + z["w"]) * 10**7 + z["t"]
    order = np.argsort(key)
    clocks = np.r_[key[order], 10**18]
    killers = np.r_[z["p"][order], -1]

    def shot(i, j):
        ref = (base + j) * 10**7 + tick
        t = np.searchsorted(clocks, ref, "right")
        return (clocks[t] - ref <= stop) & (killers[t] == i)

    a.update(lag=lag, y=np.c_[lag < 999, lag <= 64, give < 999, take < 999, shot(w, p), shot(p, w)].astype("f"))
    count = events(z)
    own = x[q, w]
    prev = z["x"][u, 1, w]
    delta = own[:, :3] - prev[:, :3]
    speed = np.linalg.norm(delta, axis=1)
    yaw, pitch = np.deg2rad(own[:, 3:5]).T
    aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]

    def geometry(pos):
        diff = pos - own[:, :3]
        dist = np.linalg.norm(diff, axis=1)
        direction = diff / dist[:, None].clip(1)
        align = (direction * aim).sum(1)
        along = (direction * delta).sum(1)
        return np.c_[
            dist, np.exp(-dist / 600), align, np.exp(10 * (align - 1)), along, along * np.exp(-dist / 600), diff[:, 2]
        ]

    cues = np.column_stack(
        [count(key, h - 16, h, (base + w) * 10**7 + tick) for key in ("step", "shot", "give", "take") for h in (-16, 0)]
    )
    basic = np.c_[
        w < 5,
        z["p"][u] == w,
        z["p"][u] == p,
        live[q, :5].sum(1),
        live[q, 5:].sum(1),
        (tick - z["start"][u]) / 6400,
        own[:, 5:8],
        own[:, 8].clip(0, 30),
        own[:, 9:12],
        own[:, 14] > 0,
        speed,
        cues,
    ]

    def memory(name):
        seen = a[name + "_seen"]
        age = np.c_[seen, np.exp(-a[name + "_lag"] / 128) * seen, a[name + "_count"]]
        return age, geometry(a[name + "_loc"]) * seen[:, None], geometry(a[name + "_wrong"]) * seen[:, None]

    personal = memory("own")
    ally = memory("team")
    current = geometry(x[q, p, :3])
    with np.load(CACHE) as f:
        nav = f["route"][q, w, p]

    def design(mode):
        def part(info, active):
            age, geo, fake = info
            return (
                np.c_[age, (fake if mode in ("wrong", "ownwrong") else geo) * (mode not in ("age", "ownage"))] * active
            )

        a0 = part(personal, mode not in ("base", "team", "now"))
        a1 = part(ally, mode not in ("base", "own", "ownwrong", "ownage", "now"))
        return np.c_[
            basic, a0, a1, current * (mode in ("now", "both", "nav")), np.exp(-nav / 600) * (mode == "nav")
        ].astype("f")

    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    s = a["s"][a["q"]]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "age", "wrong", "own", "ownwrong", "ownage", "team", "base", "now", "both", "nav"):
            if split != "strict" and mode in ("ownwrong", "ownage", "team"):
                continue
            x = design(mode)
            a[split + "_" + mode] = fit(x, a["y"], tr[:, s], te[:, s], 249, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
