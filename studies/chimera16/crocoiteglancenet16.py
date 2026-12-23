"""Personal history refits at all eligible feeds. No current rival
coordinates or ally observation enters the personal models."""

import numpy as np
from crocoitefeednet16 import ROOT, development, events, fit, g, k, sample, torch
from crocoiteglancehistory16 import FILE as HISTORY
from crocoiteglanceroute16 import FILE as CACHE

FILE = ROOT / "crocoiteglancenet-interactions-local.npz"


def data(z):
    with np.load(HISTORY) as f:
        a = dict(f)
    q, w, p, s = [a[t] for t in ("q", "w", "p", "s")]
    u = s[q]
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    assert a["own_seen"].all()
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

    from crocoitecostnet16 import rotate
    from crocoitepreaimphys16 import forward

    with np.load(CACHE) as f:
        np.testing.assert_array_equal(u, f["u"])
        route = f["route"]
    a["u"] = u
    a["screen"] = ~z["view"][u, 3, w, p]
    a["trade"] = z["p"][u] == p
    a["winner"] = z["p"][u] == w
    a["blind"] = own[:, 14] > 0
    a["smoke"] = z["veil"][u, 3, w, p]
    a["y"] = np.c_[a["y"], count("dead", w * 0, stop, (base + w) * 10**7 + tick) > 0].astype("f")
    angle = forward(prev[:, 3:5])
    other = forward(x[q, rotate(live)[q, w], 3:5])
    age = np.c_[np.log1p(a["own_lag"]), np.exp(-a["own_lag"] / 64), np.log1p(a["own_count"])]

    def design(mode):
        fake = mode == "wrong"
        point = a["own_wrong" if fake else "own_loc"]
        vec = geometry(point)
        unit = (point - own[:, :3]) / vec[:, 0, None].clip(1)
        orient = {"past": angle, "ally": other}.get(mode, aim)
        hit = (unit * orient).sum(1).clip(-1, 1)
        theta = np.degrees(np.arccos(hit))
        dist = vec[:, [0, 1, 6]]
        look = np.c_[hit, np.exp(-theta / 15), np.exp(-theta / 3)]
        path = route[:, int(fake)]
        travel = np.c_[path, np.exp(-path / 600)]
        return np.c_[
            basic,
            age * (mode != "base"),
            dist * (mode not in ("base", "age")),
            look * (mode not in ("base", "age", "dist", "route", "move")),
            travel * (mode not in ("base", "age", "dist", "aim")),
            vec[:, 4:6] * (mode in ("move", "full")),
        ].astype("f")

    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    u = a["u"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("age", "dist", "aim", "route", "nav", "past", "wrong", "full", "base", "ally", "move"):
            if split != "strict" and mode in ("base", "ally", "move"):
                continue
            a[split + "_" + mode] = fit(design(mode), a["y"], tr[:, u], te[:, u], 373, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
